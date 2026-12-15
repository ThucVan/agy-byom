package auth

// Signing in to Anthropic with a Claude Pro/Max subscription instead of an API
// key: the same public OAuth client Claude Code uses, with PKCE and a callback
// on this machine. A pasted code covers the case where the browser is on
// another machine (or a container cannot be reached from it).
//
// Requests made with such a token are not ordinary Console API calls: they must
// carry Claude Code's identity (user agent, CLI headers and the beta flags for
// OAuth) and Claude Code's first system prompt block. ApplyAnthropicOAuthHeaders
// does the former; the proxy prepends AnthropicClaudeCodeSystemPrefix for the
// latter.

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// AnthropicOAuthAuthType is the provider auth type for a Claude subscription.
const AnthropicOAuthAuthType = "anthropic-oauth"

const (
	// anthropicOAuthClientID is Claude Code's public OAuth client.
	anthropicOAuthClientID       = "9d1c250a-e61b-44d9-88ed-5944d1962f5e"
	anthropicCopyCodeRedirectURI = "https://platform.claude.com/oauth/code/callback"
	anthropicOAuthScopes         = "org:create_api_key user:profile user:inference user:sessions:claude_code user:mcp_servers user:file_upload"
	anthropicCallbackPath        = "/callback"

	// AnthropicClaudeCodeVersion is the Claude Code build agy-byom names itself
	// as, and AnthropicClaudeCodeSystemPrefix the first system block a request
	// made with a subscription must start with.
	AnthropicClaudeCodeVersion       = "2.1.280"
	AnthropicClaudeCodeSystemPrefix  = "You are Claude Code, Anthropic's official CLI for Claude."
	anthropicOAuthLoginBrowserMethod = "browser"
	anthropicOAuthLoginCopyMethod    = "copy_code"
	anthropicAPIVersion              = "2023-06-01"
)

// Anthropic's endpoints and callback port; vars so tests can answer them.
var (
	anthropicAuthorizeURL  = "https://claude.ai/oauth/authorize"
	anthropicTokenURL      = "https://platform.claude.com/v1/oauth/token"
	anthropicModelsBaseURL = "https://api.anthropic.com"
	anthropicCallbackPort  = 53692
	anthropicSignInTimeout = 10 * time.Minute
)

// Anthropic's OAuth beta flags, sent on every subscription request.
var anthropicOAuthBetaFeatures = []string{"claude-code-20250219", "oauth-2025-04-20"}

// ErrAnthropicSignInBusy is returned when a sign-in is already waiting.
var ErrAnthropicSignInBusy = errors.New("an Anthropic sign-in is already waiting for the browser")

// Exported views of the sign-in vocabulary, for CLI flags and the Studio UI.
const (
	AnthropicLoginBrowser  = anthropicOAuthLoginBrowserMethod
	AnthropicLoginCopyCode = anthropicOAuthLoginCopyMethod

	AnthropicSignInStateIdle      = "idle"
	AnthropicSignInStateWaiting   = "waiting"
	AnthropicSignInStateFinishing = "finishing"
	AnthropicSignInStateDone      = "done"
	AnthropicSignInStateFailed    = "failed"
	AnthropicSignInStateCanceled  = "canceled"
)

// AnthropicSignInStatus is where an Anthropic sign-in is.
type AnthropicSignInStatus struct {
	State     string `json:"state"`            // idle | waiting | finishing | done | failed | canceled
	Method    string `json:"method,omitempty"` // browser | copy_code
	URL       string `json:"url,omitempty"`
	Error     string `json:"error,omitempty"`
	Warning   string `json:"warning,omitempty"`
	Manual    bool   `json:"manual,omitempty"` // the browser cannot reach a local callback: paste the code instead
	SignedIn  bool   `json:"signedIn"`
	ExpiresAt string `json:"expiresAt,omitempty"`
}

// AnthropicTokenSummary is what a signed-in subscription looks like without
// exposing the tokens themselves.
type AnthropicTokenSummary struct {
	SignedIn  bool      `json:"signedIn"`
	ExpiresAt time.Time `json:"expiresAt,omitempty"`
	UpdatedAt time.Time `json:"updatedAt,omitempty"`
	Expiring  bool      `json:"expiring,omitempty"`
}

// anthropicToken is the token file agy-byom keeps: never logged, never
// returned over the admin API.
type anthropicToken struct {
	AccessToken  string    `json:"accessToken"`
	RefreshToken string    `json:"refreshToken"`
	ExpiresAt    time.Time `json:"expiresAt"`
	UpdatedAt    time.Time `json:"updatedAt"`
}

// AnthropicModelInfo is one model Anthropic offers a subscription.
type AnthropicModelInfo struct {
	ID            string   `json:"id"`
	Name          string   `json:"name"`
	ContextWindow int      `json:"contextWindow"`
	MaxTokens     int      `json:"maxTokens"`
	Inputs        []string `json:"inputs"`
	Reasoning     bool     `json:"reasoning"`
	ThinkingMode  string   `json:"thinkingMode,omitempty"`
	Efforts       []string `json:"efforts,omitempty"`
	DefaultEffort string   `json:"defaultEffort,omitempty"`
}

// AnthropicDefaultModels are the current Claude models, used as a fallback when
// Anthropic's /v1/models endpoint cannot be reached.
func AnthropicDefaultModels() []AnthropicModelInfo {
	fullEfforts := []string{"low", "medium", "high", "xhigh", "max"}
	maxEfforts := []string{"low", "medium", "high", "max"}
	stdEfforts := []string{"low", "medium", "high"}
	imgInputs := []string{"text", "image"}
	return []AnthropicModelInfo{
		{ID: "claude-opus-5-5", Name: "Claude Opus 5.5", ContextWindow: 1000000, MaxTokens: 128000,
			Inputs: imgInputs, Reasoning: true, ThinkingMode: "anthropic-adaptive", Efforts: fullEfforts, DefaultEffort: "medium"},
		{ID: "claude-sonnet-5", Name: "Claude Sonnet 5", ContextWindow: 1000000, MaxTokens: 128000,
			Inputs: imgInputs, Reasoning: true, ThinkingMode: "anthropic-adaptive", Efforts: fullEfforts, DefaultEffort: "medium"},
		{ID: "claude-opus-5", Name: "Claude Opus 5", ContextWindow: 1000000, MaxTokens: 128000,
			Inputs: imgInputs, Reasoning: true, ThinkingMode: "anthropic-adaptive", Efforts: fullEfforts, DefaultEffort: "medium"},
		{ID: "claude-fable-5-1", Name: "Claude Fable 5.1", ContextWindow: 1000000, MaxTokens: 128000,
			Inputs: imgInputs, Reasoning: true, ThinkingMode: "anthropic-adaptive", Efforts: fullEfforts, DefaultEffort: "medium"},
		{ID: "claude-fable-5", Name: "Claude Fable 5", ContextWindow: 1000000, MaxTokens: 128000,
			Inputs: imgInputs, Reasoning: true, ThinkingMode: "anthropic-adaptive", Efforts: fullEfforts, DefaultEffort: "medium"},
		{ID: "claude-opus-4-8", Name: "Claude Opus 4.8", ContextWindow: 1000000, MaxTokens: 128000,
			Inputs: imgInputs, Reasoning: true, ThinkingMode: "anthropic-adaptive", Efforts: fullEfforts, DefaultEffort: "medium"},
		{ID: "claude-opus-4-7", Name: "Claude Opus 4.7", ContextWindow: 1000000, MaxTokens: 128000,
			Inputs: imgInputs, Reasoning: true, ThinkingMode: "anthropic-adaptive", Efforts: fullEfforts, DefaultEffort: "medium"},
		{ID: "claude-sonnet-4-6", Name: "Claude Sonnet 4.6", ContextWindow: 1000000, MaxTokens: 128000,
			Inputs: imgInputs, Reasoning: true, ThinkingMode: "anthropic-adaptive", Efforts: maxEfforts, DefaultEffort: "medium"},
		{ID: "claude-opus-4-6", Name: "Claude Opus 4.6", ContextWindow: 1000000, MaxTokens: 128000,
			Inputs: imgInputs, Reasoning: true, ThinkingMode: "anthropic-adaptive", Efforts: maxEfforts, DefaultEffort: "medium"},
		{ID: "claude-sonnet-4-5", Name: "Claude Sonnet 4.5", ContextWindow: 1000000, MaxTokens: 64000,
			Inputs: imgInputs, Reasoning: true, ThinkingMode: "anthropic-adaptive", Efforts: stdEfforts, DefaultEffort: "medium"},
		{ID: "claude-opus-4-5", Name: "Claude Opus 4.5", ContextWindow: 200000, MaxTokens: 64000,
			Inputs: imgInputs, Reasoning: true, ThinkingMode: "anthropic-adaptive", Efforts: stdEfforts, DefaultEffort: "medium"},
		{ID: "claude-haiku-4-5", Name: "Claude Haiku 4.5", ContextWindow: 200000, MaxTokens: 64000,
			Inputs: imgInputs, Reasoning: true, ThinkingMode: "anthropic-adaptive", Efforts: stdEfforts, DefaultEffort: "medium"},
	}
}

// AnthropicOAuthManager is agy-byom's Anthropic subscription: one sign-in at a
// time, and the token that outlives it.
type AnthropicOAuthManager struct {
	mu            sync.Mutex
	st            AnthropicSignInStatus
	flow          anthropicSignInFlow
	ln            net.Listener
	srv           *http.Server
	timr          *time.Timer
	modelsBaseURL string

	// tokMu serializes refreshes so a burst of requests rotates the refresh
	// token once, and keeps Status() from blocking on the network.
	tokMu sync.Mutex

	path   string
	client *http.Client
}

type anthropicSignInFlow struct {
	method      string
	verifier    string // PKCE verifier, also sent as state
	redirectURI string
	manual      bool // no local callback: the code is pasted
}

// NewAnthropicOAuthManager keeps the sign-in at tokenPath. A nil httpClient
// uses the default one.
func NewAnthropicOAuthManager(tokenPath string, httpClient *http.Client) *AnthropicOAuthManager {
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 30 * time.Second}
	}
	return &AnthropicOAuthManager{path: tokenPath, client: httpClient, st: AnthropicSignInStatus{State: "idle"}}
}

// Path is where the sign-in token is kept.
func (m *AnthropicOAuthManager) Path() string { return m.path }

// SetModelsBaseURL overrides the default base URL used by FetchModels when
// callers pass an empty baseURL (primarily for tests).
func (m *AnthropicOAuthManager) SetModelsBaseURL(baseURL string) {
	m.mu.Lock()
	m.modelsBaseURL = strings.TrimSpace(baseURL)
	m.mu.Unlock()
}

// Start opens Anthropic's sign-in page. method is "browser" (a callback on this
// machine) or "copy_code" (Anthropic shows a code to paste back).
func (m *AnthropicOAuthManager) Start(method string) (AnthropicSignInStatus, error) {
	method = strings.ToLower(strings.TrimSpace(method))
	if method == "" {
		method = anthropicOAuthLoginBrowserMethod
	}
	if method != anthropicOAuthLoginBrowserMethod && method != anthropicOAuthLoginCopyMethod {
		return AnthropicSignInStatus{}, fmt.Errorf("unknown Anthropic login method %q (want %q or %q)",
			method, anthropicOAuthLoginBrowserMethod, anthropicOAuthLoginCopyMethod)
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	if m.st.State == "waiting" || m.st.State == "finishing" {
		return m.statusLocked(), ErrAnthropicSignInBusy
	}

	verifier := anthropicRandomToken(48)
	flow := anthropicSignInFlow{method: anthropicOAuthLoginCopyMethod, verifier: verifier, manual: true,
		redirectURI: anthropicCopyCodeRedirectURI}
	if method == anthropicOAuthLoginBrowserMethod {
		if ln, port := m.listenLocked(); ln != nil {
			flow = anthropicSignInFlow{method: anthropicOAuthLoginBrowserMethod, verifier: verifier,
				redirectURI: fmt.Sprintf("http://localhost:%d%s", port, anthropicCallbackPath)}
			m.ln = ln
			m.srv = &http.Server{Handler: http.HandlerFunc(m.handleCallback), ReadHeaderTimeout: 10 * time.Second}
			srv := m.srv
			go func() { _ = srv.Serve(ln) }()
		} else {
			// No local callback: keep the documented redirect and let the user
			// paste what the browser ends up on.
			flow.redirectURI = fmt.Sprintf("http://localhost:%d%s", anthropicCallbackPort, anthropicCallbackPath)
		}
	}

	m.flow = flow
	m.st = AnthropicSignInStatus{State: "waiting", Method: flow.method, Manual: flow.manual,
		URL: anthropicAuthorizeURLFor(flow.redirectURI, verifier), SignedIn: m.SignedIn()}
	m.timr = time.AfterFunc(anthropicSignInTimeout, m.expire)
	return m.st, nil
}

// listenLocked binds the preferred callback port, then any free one.
func (m *AnthropicOAuthManager) listenLocked() (net.Listener, int) {
	for _, port := range []int{anthropicCallbackPort, 0} {
		ln, err := net.Listen("tcp", fmt.Sprintf("127.0.0.1:%d", port))
		if err != nil {
			continue
		}
		if addr, ok := ln.Addr().(*net.TCPAddr); ok {
			return ln, addr.Port
		}
		_ = ln.Close()
	}
	return nil, 0
}

// anthropicAuthorizeURLFor builds Anthropic's sign-in URL for a PKCE verifier.
func anthropicAuthorizeURLFor(redirectURI, verifier string) string {
	q := url.Values{}
	q.Set("code", "true")
	q.Set("client_id", anthropicOAuthClientID)
	q.Set("response_type", "code")
	q.Set("redirect_uri", redirectURI)
	q.Set("scope", anthropicOAuthScopes)
	q.Set("code_challenge", anthropicPKCE(verifier))
	q.Set("code_challenge_method", "S256")
	q.Set("state", verifier)

	base := anthropicAuthorizeURL
	sep := "?"
	if strings.Contains(base, "?") {
		sep = "&"
	}
	return base + sep + q.Encode()
}

// Status is where the sign-in is now.
func (m *AnthropicOAuthManager) Status() AnthropicSignInStatus {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.statusLocked()
}

func (m *AnthropicOAuthManager) statusLocked() AnthropicSignInStatus {
	st := m.st
	st.SignedIn = m.SignedIn()
	return st
}

// Cancel stops a sign-in that is still waiting.
func (m *AnthropicOAuthManager) Cancel() AnthropicSignInStatus {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.st.State == "waiting" || m.st.State == "finishing" {
		m.st = AnthropicSignInStatus{State: "canceled", SignedIn: m.SignedIn()}
		m.stopLocked()
	}
	return m.statusLocked()
}

func (m *AnthropicOAuthManager) expire() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.st.State == "waiting" || m.st.State == "finishing" {
		m.st = AnthropicSignInStatus{State: "failed", Error: "the Anthropic sign-in timed out; start it again", SignedIn: m.SignedIn()}
		m.stopLocked()
	}
}

func (m *AnthropicOAuthManager) stopLocked() {
	if m.timr != nil {
		m.timr.Stop()
		m.timr = nil
	}
	if m.srv != nil {
		_ = m.srv.Close()
		m.srv = nil
	}
	if m.ln != nil {
		_ = m.ln.Close()
		m.ln = nil
	}
}

// stopLaterLocked closes the callback server once the browser has its page.
func (m *AnthropicOAuthManager) stopLaterLocked() {
	timer, srv, ln := m.timr, m.srv, m.ln
	m.timr, m.srv, m.ln = nil, nil, nil
	stop := func() {
		if timer != nil {
			timer.Stop()
		}
		if srv != nil {
			_ = srv.Close()
		}
		if ln != nil {
			_ = ln.Close()
		}
	}
	time.AfterFunc(200*time.Millisecond, stop)
}

// fail ends the sign-in with an error.
func (m *AnthropicOAuthManager) fail(msg string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.st.State != "waiting" && m.st.State != "finishing" {
		return
	}
	m.st = AnthropicSignInStatus{State: "failed", Error: msg, SignedIn: m.SignedIn()}
	m.stopLaterLocked()
}

// SubmitCode finishes a sign-in with what the user pasted: the authorization
// code alone, a "code#state" pair, or the whole redirect URL.
func (m *AnthropicOAuthManager) SubmitCode(ctx context.Context, rawInput string) (AnthropicSignInStatus, error) {
	code, state := ParseAnthropicAuthInput(rawInput)
	if code == "" {
		return m.Status(), errors.New("no authorization code in what was pasted")
	}
	// A pasted code is only valid for the sign-in that issued its URL: its
	// state carries that flow's PKCE verifier.
	switch m.Status().State {
	case "waiting", "finishing":
	default:
		return m.Status(), errors.New("no Anthropic sign-in is waiting; start one first, then paste the code it gave you")
	}
	if err := m.complete(ctx, code, state); err != nil {
		return m.Status(), err
	}
	return m.Status(), nil
}

// complete claims the waiting sign-in, trades the code for tokens and keeps
// them.
func (m *AnthropicOAuthManager) complete(ctx context.Context, code, state string) error {
	m.mu.Lock()
	if m.st.State != "waiting" {
		m.mu.Unlock()
		return errors.New("this Anthropic sign-in is over; start it again")
	}
	flow := m.flow
	m.mu.Unlock()

	if state == "" {
		state = flow.verifier
	}
	if state != flow.verifier {
		msg := "this code belongs to a different sign-in; start it again"
		m.fail(msg)
		return errors.New(msg)
	}

	m.mu.Lock()
	if m.st.State != "waiting" {
		m.mu.Unlock()
		return errors.New("this Anthropic sign-in is over; start it again")
	}
	m.st.State = "finishing"
	m.mu.Unlock()

	tok, err := m.exchange(ctx, code, state, flow.redirectURI)
	if err != nil {
		m.fail(err.Error())
		return err
	}
	if err := m.save(tok); err != nil {
		m.fail(err.Error())
		return err
	}

	m.mu.Lock()
	if m.st.State != "finishing" {
		// Cancel() or expire() ended the flow while Anthropic was answering.
		// That verdict stands; "done" must not overwrite it.
		m.mu.Unlock()
		return errors.New("this Anthropic sign-in was canceled")
	}
	m.st = AnthropicSignInStatus{State: "done", Method: flow.method, SignedIn: true,
		ExpiresAt: tok.ExpiresAt.UTC().Format(time.RFC3339)}
	m.stopLaterLocked()
	m.mu.Unlock()
	return nil
}

// handleCallback is the browser back from Anthropic's sign-in page.
func (m *AnthropicOAuthManager) handleCallback(w http.ResponseWriter, r *http.Request) {
	// The answer carries an authorization code: never let a proxy or the
	// browser's back/forward cache keep it.
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Referrer-Policy", "no-referrer")

	m.mu.Lock()
	port := 0
	if m.ln != nil {
		if addr, ok := m.ln.Addr().(*net.TCPAddr); ok {
			port = addr.Port
		}
	}
	m.mu.Unlock()

	// Only this machine's browser may deliver a callback.
	if r.Method != http.MethodGet || !kiroCallbackHostOK(r.Host, port) || r.URL.Path != anthropicCallbackPath {
		http.NotFound(w, r)
		return
	}

	q := r.URL.Query()
	if e := q.Get("error"); e != "" {
		msg := q.Get("error_description")
		if msg == "" {
			msg = e
		}
		m.fail(msg)
		writeSignInResultPage(w, false, "Sign-in didn't finish", msg)
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), 30*time.Second)
	defer cancel()
	if err := m.complete(ctx, q.Get("code"), q.Get("state")); err != nil {
		writeSignInResultPage(w, false, "Sign-in didn't finish", err.Error())
		return
	}
	writeSignInResultPage(w, true, "You're signed in", "Claude is added to BYOM Studio. You can close this tab.")
}

// ParseAnthropicAuthInput reads a pasted code in any of the shapes Anthropic
// and a browser hand back: a redirect URL, "code#state", "code=...&state=...",
// or the bare code.
func ParseAnthropicAuthInput(input string) (code, state string) {
	value := strings.TrimSpace(input)
	if value == "" {
		return "", ""
	}
	if u, err := url.Parse(value); err == nil && (u.Scheme != "" || strings.HasPrefix(value, "?")) {
		q := u.Query()
		return strings.TrimSpace(q.Get("code")), strings.TrimSpace(q.Get("state"))
	}
	if i := strings.Index(value, "#"); i >= 0 {
		return strings.TrimSpace(value[:i]), strings.TrimSpace(value[i+1:])
	}
	if strings.Contains(value, "code=") {
		q, err := url.ParseQuery(strings.TrimPrefix(value, "?"))
		if err == nil {
			return strings.TrimSpace(q.Get("code")), strings.TrimSpace(q.Get("state"))
		}
	}
	return value, ""
}

// AccessToken returns a usable token, refreshing it when it is about to expire.
func (m *AnthropicOAuthManager) AccessToken(ctx context.Context) (string, error) {
	m.tokMu.Lock()
	defer m.tokMu.Unlock()

	tok, err := m.load()
	if err != nil {
		return "", err
	}
	if tok.AccessToken == "" {
		return "", errors.New("Anthropic isn't signed in; sign in from BYOM Studio or run `agy-byom anthropic login`")
	}
	if time.Until(tok.ExpiresAt) > time.Minute {
		return tok.AccessToken, nil
	}
	if tok.RefreshToken == "" {
		return "", errors.New("Anthropic's sign-in has expired; sign in again")
	}
	next, err := m.refresh(ctx, tok.RefreshToken)
	if err != nil {
		return "", err
	}
	if err := m.save(next); err != nil {
		return "", err
	}
	return next.AccessToken, nil
}

// forceRefreshToken rotates the stored OAuth token immediately, used after a
// 401 from an upstream endpoint.
func (m *AnthropicOAuthManager) forceRefreshToken(ctx context.Context) (string, error) {
	m.tokMu.Lock()
	defer m.tokMu.Unlock()

	tok, err := m.load()
	if err != nil {
		return "", err
	}
	if tok.RefreshToken == "" {
		return "", errors.New("Anthropic's sign-in has expired; sign in again")
	}
	next, err := m.refresh(ctx, tok.RefreshToken)
	if err != nil {
		return "", err
	}
	if err := m.save(next); err != nil {
		return "", err
	}
	return next.AccessToken, nil
}

type anthropicCapabilityFlag struct {
	Supported bool `json:"supported"`
}

type anthropicModelsPage struct {
	Data []struct {
		ID             string `json:"id"`
		DisplayName    string `json:"display_name"`
		MaxInputTokens int    `json:"max_input_tokens"`
		MaxTokens      int    `json:"max_tokens"`
		Capabilities   *struct {
			ImageInput *anthropicCapabilityFlag `json:"image_input"`
			Thinking   *struct {
				Supported bool `json:"supported"`
				Types     *struct {
					Adaptive *anthropicCapabilityFlag `json:"adaptive"`
					Enabled  *anthropicCapabilityFlag `json:"enabled"`
				} `json:"types"`
			} `json:"thinking"`
			Effort *struct {
				Supported bool                     `json:"supported"`
				Low       *anthropicCapabilityFlag `json:"low"`
				Medium    *anthropicCapabilityFlag `json:"medium"`
				High      *anthropicCapabilityFlag `json:"high"`
				XHigh     *anthropicCapabilityFlag `json:"xhigh"`
				Max       *anthropicCapabilityFlag `json:"max"`
			} `json:"effort"`
		} `json:"capabilities"`
	} `json:"data"`
	HasMore bool   `json:"has_more"`
	LastID  string `json:"last_id"`
}

// FetchModels queries Anthropic's /v1/models endpoint using the stored OAuth
// subscription token (refreshing once on 401) and returns all live models with
// their advertised capacities and reasoning capabilities.
func (m *AnthropicOAuthManager) FetchModels(ctx context.Context, baseURL string) ([]AnthropicModelInfo, string, error) {
	root := strings.TrimSpace(baseURL)
	if root == "" {
		m.mu.Lock()
		root = m.modelsBaseURL
		m.mu.Unlock()
	}
	if root == "" {
		root = anthropicModelsBaseURL
	}
	root = strings.TrimRight(root, "/")
	root = strings.TrimSuffix(root, "/v1")
	endpoint := root + "/v1/models"

	token, err := m.AccessToken(ctx)
	if err != nil {
		return nil, endpoint, err
	}

	fallbackByID := make(map[string]AnthropicModelInfo)
	for _, fm := range AnthropicDefaultModels() {
		fallbackByID[strings.ToLower(fm.ID)] = fm
	}
	lookupFallback := func(id string) (AnthropicModelInfo, bool) {
		low := strings.ToLower(id)
		if fm, ok := fallbackByID[low]; ok {
			return fm, true
		}
		// Match dated IDs like claude-opus-4-5-20251101 to claude-opus-4-5.
		if idx := strings.LastIndex(low, "-"); idx > 0 && len(low)-idx-1 == 8 {
			allDigits := true
			for _, r := range low[idx+1:] {
				if r < '0' || r > '9' {
					allDigits = false
					break
				}
			}
			if allDigits {
				if fm, ok := fallbackByID[low[:idx]]; ok {
					return fm, true
				}
			}
		}
		return AnthropicModelInfo{}, false
	}

	seen := make(map[string]bool)
	seenCursors := make(map[string]bool)
	models := make([]AnthropicModelInfo, 0, 16)
	afterID := ""
	refreshed := false

	for page := 0; page < 10; page++ {
		reqURL := endpoint + "?limit=100"
		if afterID != "" {
			reqURL += "&after_id=" + url.QueryEscape(afterID)
		}

		var body []byte
		for attempt := 0; attempt < 2; attempt++ {
			req, rerr := http.NewRequestWithContext(ctx, http.MethodGet, reqURL, nil)
			if rerr != nil {
				return nil, endpoint, fmt.Errorf("invalid Anthropic models URL: %w", rerr)
			}
			ApplyAnthropicOAuthHeaders(req, token)
			req.Header.Set("anthropic-version", anthropicAPIVersion)

			res, derr := m.client.Do(req)
			if derr != nil {
				return nil, endpoint, fmt.Errorf("fetching Anthropic models: %w", derr)
			}
			b, readErr := io.ReadAll(io.LimitReader(res.Body, (2<<20)+1))
			res.Body.Close()
			if readErr != nil {
				return nil, endpoint, fmt.Errorf("reading Anthropic models response: %w", readErr)
			}
			if len(b) > 2<<20 {
				return nil, endpoint, errors.New("Anthropic models response exceeded 2 MiB limit")
			}
			if res.StatusCode == http.StatusUnauthorized && !refreshed {
				refreshed = true
				nextTok, ferr := m.forceRefreshToken(ctx)
				if ferr == nil && nextTok != "" {
					token = nextTok
					continue
				}
			}
			if res.StatusCode < 200 || res.StatusCode >= 300 {
				return nil, endpoint, fmt.Errorf("Anthropic /v1/models returned HTTP %d", res.StatusCode)
			}
			body = b
			break
		}

		var parsed anthropicModelsPage
		if err := json.Unmarshal(body, &parsed); err != nil {
			return nil, endpoint, fmt.Errorf("decoding Anthropic models response: %w", err)
		}

		for _, entry := range parsed.Data {
			id := strings.TrimSpace(entry.ID)
			if id == "" || seen[id] {
				continue
			}
			seen[id] = true

			fb, hasFB := lookupFallback(id)
			name := strings.TrimSpace(entry.DisplayName)
			if name == "" {
				if hasFB && fb.Name != "" {
					name = fb.Name
				} else {
					name = id
				}
			}

			ctxWin := entry.MaxInputTokens
			if ctxWin <= 0 {
				if hasFB && fb.ContextWindow > 0 {
					ctxWin = fb.ContextWindow
				} else {
					ctxWin = 200000
				}
			}
			maxOut := entry.MaxTokens
			if maxOut <= 0 {
				if hasFB && fb.MaxTokens > 0 {
					maxOut = fb.MaxTokens
				} else {
					maxOut = 64000
				}
			}

			inputs := []string{"text", "image"}
			reasoning := true
			thinkingMode := "anthropic-adaptive"
			var efforts []string

			if caps := entry.Capabilities; caps != nil {
				if caps.ImageInput != nil {
					if caps.ImageInput.Supported {
						inputs = []string{"text", "image"}
					} else {
						inputs = []string{"text"}
					}
				}
				if caps.Thinking != nil {
					reasoning = caps.Thinking.Supported
					if !reasoning {
						thinkingMode = ""
					} else if caps.Thinking.Types != nil {
						switch {
						case caps.Thinking.Types.Adaptive != nil && caps.Thinking.Types.Adaptive.Supported:
							thinkingMode = "anthropic-adaptive"
						case caps.Thinking.Types.Enabled != nil && caps.Thinking.Types.Enabled.Supported:
							thinkingMode = "enabled"
						default:
							thinkingMode = "anthropic-adaptive"
						}
					}
				}
				if caps.Effort != nil && caps.Effort.Supported {
					levels := []struct {
						name string
						flag *anthropicCapabilityFlag
					}{
						{"low", caps.Effort.Low},
						{"medium", caps.Effort.Medium},
						{"high", caps.Effort.High},
						{"xhigh", caps.Effort.XHigh},
						{"max", caps.Effort.Max},
					}
					for _, lv := range levels {
						if lv.flag != nil && lv.flag.Supported {
							efforts = append(efforts, lv.name)
						}
					}
				}
			}

			if len(efforts) == 0 && reasoning {
				if hasFB && len(fb.Efforts) > 0 {
					efforts = append([]string(nil), fb.Efforts...)
				} else {
					efforts = []string{"low", "medium", "high"}
				}
			}

			defaultEffort := ""
			if len(efforts) > 0 {
				defaultEffort = efforts[0]
				for _, e := range efforts {
					if e == "medium" {
						defaultEffort = "medium"
						break
					}
				}
			}

			models = append(models, AnthropicModelInfo{
				ID:            id,
				Name:          name,
				ContextWindow: ctxWin,
				MaxTokens:     maxOut,
				Inputs:        inputs,
				Reasoning:     reasoning,
				ThinkingMode:  thinkingMode,
				Efforts:       efforts,
				DefaultEffort: defaultEffort,
			})
		}

		if !parsed.HasMore || strings.TrimSpace(parsed.LastID) == "" || seenCursors[parsed.LastID] {
			break
		}
		seenCursors[parsed.LastID] = true
		afterID = parsed.LastID
	}

	if len(models) == 0 {
		return nil, endpoint, errors.New("Anthropic returned no models")
	}
	return models, endpoint, nil
}

// Summary describes the stored sign-in without exposing any token.
func (m *AnthropicOAuthManager) Summary() AnthropicTokenSummary {
	tok, err := m.load()
	if err != nil || tok.AccessToken == "" {
		return AnthropicTokenSummary{}
	}
	return AnthropicTokenSummary{SignedIn: true, ExpiresAt: tok.ExpiresAt, UpdatedAt: tok.UpdatedAt,
		Expiring: time.Until(tok.ExpiresAt) <= time.Minute}
}

// SignedIn reports whether agy-byom holds an Anthropic subscription token.
func (m *AnthropicOAuthManager) SignedIn() bool {
	tok, err := m.load()
	return err == nil && tok.AccessToken != ""
}

// SignOut forgets the stored sign-in and stops any sign-in in progress.
func (m *AnthropicOAuthManager) SignOut() error {
	m.Cancel()
	if err := os.Remove(m.path); err != nil && !os.IsNotExist(err) {
		return err
	}
	return nil
}

func (m *AnthropicOAuthManager) load() (anthropicToken, error) {
	b, err := os.ReadFile(m.path)
	if err != nil {
		if os.IsNotExist(err) {
			return anthropicToken{}, nil
		}
		return anthropicToken{}, err
	}
	var tok anthropicToken
	if err := json.Unmarshal(b, &tok); err != nil {
		return anthropicToken{}, fmt.Errorf("the saved Anthropic sign-in is unreadable: %w", err)
	}
	return tok, nil
}

func (m *AnthropicOAuthManager) save(tok anthropicToken) error {
	tok.UpdatedAt = time.Now().UTC()
	if err := os.MkdirAll(filepath.Dir(m.path), 0o700); err != nil {
		return err
	}
	b, err := json.MarshalIndent(tok, "", "  ")
	if err != nil {
		return err
	}
	return writeFileAtomic(m.path, append(b, '\n'), 0o600)
}

// anthropicTokenResponse is what both the code exchange and the refresh return.
type anthropicTokenResponse struct {
	AccessToken  string `json:"access_token"`
	RefreshToken string `json:"refresh_token"`
	ExpiresIn    int    `json:"expires_in"`
}

func (m *AnthropicOAuthManager) exchange(ctx context.Context, code, state, redirectURI string) (anthropicToken, error) {
	var out anthropicTokenResponse
	body := map[string]string{
		"grant_type":    "authorization_code",
		"client_id":     anthropicOAuthClientID,
		"code":          code,
		"state":         state,
		"redirect_uri":  redirectURI,
		"code_verifier": m.currentVerifier(),
	}
	if err := anthropicPostJSON(ctx, m.client, anthropicTokenURL, body, &out); err != nil {
		return anthropicToken{}, err
	}
	return anthropicTokenFromResponse(out)
}

func (m *AnthropicOAuthManager) currentVerifier() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.flow.verifier
}

func (m *AnthropicOAuthManager) refresh(ctx context.Context, refreshToken string) (anthropicToken, error) {
	var out anthropicTokenResponse
	body := map[string]string{
		"grant_type":    "refresh_token",
		"client_id":     anthropicOAuthClientID,
		"refresh_token": refreshToken,
	}
	if err := anthropicPostJSON(ctx, m.client, anthropicTokenURL, body, &out); err != nil {
		return anthropicToken{}, err
	}
	next, err := anthropicTokenFromResponse(out)
	if err != nil {
		return anthropicToken{}, err
	}
	if next.RefreshToken == "" {
		// Anthropic may not rotate the refresh token on every refresh.
		next.RefreshToken = refreshToken
	}
	return next, nil
}

func anthropicTokenFromResponse(out anthropicTokenResponse) (anthropicToken, error) {
	if strings.TrimSpace(out.AccessToken) == "" {
		return anthropicToken{}, errors.New("Anthropic sent back no access token")
	}
	expiresIn := out.ExpiresIn
	if expiresIn <= 0 {
		expiresIn = 3600
	}
	// Renew five minutes before Anthropic expires the token, as Claude Code
	// does, so a long request never starts on a dead token.
	return anthropicToken{
		AccessToken:  out.AccessToken,
		RefreshToken: out.RefreshToken,
		ExpiresAt:    time.Now().Add(time.Duration(expiresIn)*time.Second - 5*time.Minute).UTC(),
	}, nil
}

func anthropicPostJSON(ctx context.Context, client *http.Client, u string, body any, dst any) error {
	b, err := json.Marshal(body)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, u, strings.NewReader(string(b)))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")

	res, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("talking to Anthropic's sign-in service: %w", err)
	}
	defer res.Body.Close()
	out, _ := io.ReadAll(io.LimitReader(res.Body, 1<<20))
	if res.StatusCode/100 != 2 {
		var e struct {
			Error            string `json:"error"`
			ErrorDescription string `json:"error_description"`
		}
		_ = json.Unmarshal(out, &e)
		msg := e.ErrorDescription
		if msg == "" {
			msg = e.Error
		}
		if msg == "" {
			msg = http.StatusText(res.StatusCode)
		}
		return fmt.Errorf("Anthropic refused the sign-in (%d): %s", res.StatusCode, msg)
	}
	return json.Unmarshal(out, dst)
}

// IsAnthropicOAuthToken reports whether a credential is a Claude subscription
// token rather than an API key.
func IsAnthropicOAuthToken(token string) bool {
	trimmed := strings.TrimSpace(token)
	return trimmed != "" && strings.Contains(trimmed, "sk-ant-oat")
}

// ApplyAnthropicOAuthHeaders makes an outbound Messages request look like
// Claude Code's, which is what a subscription token is accepted for.
func ApplyAnthropicOAuthHeaders(req *http.Request, token string) {
	token = strings.TrimSpace(token)
	if req == nil || token == "" {
		return
	}
	// A subscription token is a bearer credential; leaving x-api-key set would
	// make Anthropic read the request as a Console API call.
	req.Header.Del("x-api-key")
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("anthropic-dangerous-direct-browser-access", "true")
	req.Header.Set("User-Agent", "claude-cli/"+AnthropicClaudeCodeVersion)
	req.Header.Set("x-app", "cli")
	mergeAnthropicBetaHeader(req.Header, anthropicOAuthBetaFeatures...)
}

// mergeAnthropicBetaHeader adds beta flags without dropping ones the caller
// already asked for or repeating any.
func mergeAnthropicBetaHeader(h http.Header, features ...string) {
	var merged []string
	seen := map[string]bool{}
	add := func(f string) {
		f = strings.TrimSpace(f)
		if f == "" || seen[f] {
			return
		}
		seen[f] = true
		merged = append(merged, f)
	}
	for _, existing := range h.Values("anthropic-beta") {
		for _, f := range strings.Split(existing, ",") {
			add(f)
		}
	}
	for _, f := range features {
		add(f)
	}
	if len(merged) == 0 {
		return
	}
	h.Set("anthropic-beta", strings.Join(merged, ","))
}

func anthropicPKCE(verifier string) string {
	sum := sha256.Sum256([]byte(verifier))
	return base64.RawURLEncoding.EncodeToString(sum[:])
}

func anthropicRandomToken(n int) string {
	b := make([]byte, n)
	_, _ = rand.Read(b)
	return base64.RawURLEncoding.EncodeToString(b)
}

// writeSignInResultPage is the tab the browser is left on.
func writeSignInResultPage(w http.ResponseWriter, ok bool, title, msg string) {
	kiroSignInPage(w, ok, title, msg)
}

package auth

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// anthropicTokenServer stands in for Anthropic's token endpoint and records what
// the manager sends it.
type anthropicTokenServer struct {
	srv   *httptest.Server
	mu    sync.Mutex
	bodys []map[string]string
	hits  int32
}

func newAnthropicTokenServer(t *testing.T, accessToken string) *anthropicTokenServer {
	t.Helper()
	ts := &anthropicTokenServer{}
	ts.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&ts.hits, 1)
		var body map[string]string
		_ = json.NewDecoder(r.Body).Decode(&body)
		ts.mu.Lock()
		ts.bodys = append(ts.bodys, body)
		ts.mu.Unlock()

		grant := body["grant_type"]
		out := map[string]any{"access_token": accessToken, "expires_in": 3600}
		if grant == "authorization_code" {
			out["refresh_token"] = "refresh-from-code"
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(out)
	}))
	t.Cleanup(ts.srv.Close)
	return ts
}

func (ts *anthropicTokenServer) bodyAt(i int) map[string]string {
	ts.mu.Lock()
	defer ts.mu.Unlock()
	if i < 0 || i >= len(ts.bodys) {
		return nil
	}
	return ts.bodys[i]
}

// overrideAnthropicEndpoints points the manager at the test server and frees the
// callback port, restoring both when the test ends.
func overrideAnthropicEndpoints(t *testing.T, tokenURL string) {
	t.Helper()
	prevURL, prevPort := anthropicTokenURL, anthropicCallbackPort
	anthropicTokenURL = tokenURL
	anthropicCallbackPort = 0
	t.Cleanup(func() {
		anthropicTokenURL = prevURL
		anthropicCallbackPort = prevPort
	})
}

func writeAnthropicTokenFile(t *testing.T, path string, tok anthropicToken) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatalf("mkdir: %v", err)
	}
	b, err := json.Marshal(tok)
	if err != nil {
		t.Fatalf("marshal token: %v", err)
	}
	if err := os.WriteFile(path, b, 0o600); err != nil {
		t.Fatalf("write token: %v", err)
	}
}

func TestParseAnthropicAuthInput(t *testing.T) {
	cases := []struct {
		name      string
		input     string
		wantCode  string
		wantState string
	}{
		{
			name:      "redirect url",
			input:     "http://localhost:53692/callback?code=abc123&state=verifier-xyz",
			wantCode:  "abc123",
			wantState: "verifier-xyz",
		},
		{
			name:      "platform redirect url without state",
			input:     "https://platform.claude.com/oauth/code/callback?code=abc123",
			wantCode:  "abc123",
			wantState: "",
		},
		{
			name:      "code hash state",
			input:     "abc123#verifier-xyz",
			wantCode:  "abc123",
			wantState: "verifier-xyz",
		},
		{
			name:      "query fragment",
			input:     "code=abc123&state=verifier-xyz",
			wantCode:  "abc123",
			wantState: "verifier-xyz",
		},
		{
			name:      "leading question mark",
			input:     "?code=abc123&state=verifier-xyz",
			wantCode:  "abc123",
			wantState: "verifier-xyz",
		},
		{
			name:      "bare code",
			input:     "  abc123  ",
			wantCode:  "abc123",
			wantState: "",
		},
		{name: "empty", input: "   ", wantCode: "", wantState: ""},
		{name: "nothing at all", input: "", wantCode: "", wantState: ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			code, state := ParseAnthropicAuthInput(tc.input)
			if code != tc.wantCode || state != tc.wantState {
				t.Fatalf("ParseAnthropicAuthInput(%q) = (%q, %q), want (%q, %q)",
					tc.input, code, state, tc.wantCode, tc.wantState)
			}
		})
	}
}

func TestAnthropicBrowserSignInCompletes(t *testing.T) {
	const wantToken = "sk-ant-oat-test-access"
	ts := newAnthropicTokenServer(t, wantToken)
	overrideAnthropicEndpoints(t, ts.srv.URL)

	tokenPath := filepath.Join(t.TempDir(), "anthropic-oauth.json")
	mgr := NewAnthropicOAuthManager(tokenPath, ts.srv.Client())

	st, err := mgr.Start(AnthropicLoginBrowser)
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	if st.State != AnthropicSignInStateWaiting {
		t.Fatalf("state after Start = %q, want waiting", st.State)
	}
	if st.Manual {
		t.Fatal("browser sign-in must not be manual")
	}

	authURL, err := url.Parse(st.URL)
	if err != nil {
		t.Fatalf("parse authorize URL: %v", err)
	}
	q := authURL.Query()
	if got := q.Get("client_id"); got != anthropicOAuthClientID {
		t.Fatalf("client_id = %q, want %q", got, anthropicOAuthClientID)
	}
	if got := q.Get("code_challenge_method"); got != "S256" {
		t.Fatalf("code_challenge_method = %q, want S256", got)
	}
	if got := q.Get("code_challenge"); got == "" {
		t.Fatal("authorize URL has no code_challenge")
	}
	state := q.Get("state")
	if state == "" {
		t.Fatal("authorize URL has no state")
	}
	redirect, err := url.Parse(q.Get("redirect_uri"))
	if err != nil {
		t.Fatalf("parse redirect_uri: %v", err)
	}
	if redirect.Hostname() != "localhost" {
		t.Fatalf("redirect host = %q, want localhost", redirect.Hostname())
	}
	port := redirect.Port()
	if port == "" || port == "0" {
		t.Fatalf("redirect_uri has no bound port: %q", q.Get("redirect_uri"))
	}

	// The browser comes back with the code and the state it was given.
	cbURL := fmt.Sprintf("http://127.0.0.1:%s%s?code=the-code&state=%s", port, anthropicCallbackPath, url.QueryEscape(state))
	req, err := http.NewRequest(http.MethodGet, cbURL, nil)
	if err != nil {
		t.Fatalf("build callback request: %v", err)
	}
	req.Host = "localhost:" + port
	res, err := ts.srv.Client().Do(req)
	if err != nil {
		t.Fatalf("callback: %v", err)
	}
	res.Body.Close()
	if res.StatusCode != http.StatusOK {
		t.Fatalf("callback status = %d, want 200", res.StatusCode)
	}

	final := mgr.Status()
	if final.State != AnthropicSignInStateDone {
		t.Fatalf("final state = %q (%s), want done", final.State, final.Error)
	}
	if !final.SignedIn {
		t.Fatal("final status must report signed-in")
	}

	body := ts.bodyAt(0)
	for field, want := range map[string]string{
		"grant_type":   "authorization_code",
		"code":         "the-code",
		"state":        state,
		"client_id":    anthropicOAuthClientID,
		"redirect_uri": q.Get("redirect_uri"),
	} {
		if got := body[field]; got != want {
			t.Errorf("token request %s = %q, want %q", field, got, want)
		}
	}
	if strings.TrimSpace(body["code_verifier"]) == "" {
		t.Error("token request sent no code_verifier")
	}
	if body["code_verifier"] != state {
		t.Errorf("code_verifier = %q, want the verifier also sent as state (%q)", body["code_verifier"], state)
	}

	tok, err := mgr.AccessToken(context.Background())
	if err != nil {
		t.Fatalf("AccessToken: %v", err)
	}
	if tok != wantToken {
		t.Fatalf("AccessToken = %q, want %q", tok, wantToken)
	}
	if !mgr.SignedIn() {
		t.Fatal("SignedIn must be true after a completed sign-in")
	}

	if runtime.GOOS != "windows" {
		info, err := os.Stat(tokenPath)
		if err != nil {
			t.Fatalf("stat token file: %v", err)
		}
		if perm := info.Mode().Perm(); perm != 0o600 {
			t.Fatalf("token file mode = %o, want 600", perm)
		}
	}

	summary := mgr.Summary()
	if !summary.SignedIn {
		t.Fatal("Summary must report signed-in")
	}
	if summary.ExpiresAt.IsZero() {
		t.Fatal("Summary must report an expiry")
	}
}

func TestAnthropicCallbackRejectsStateMismatch(t *testing.T) {
	ts := newAnthropicTokenServer(t, "sk-ant-oat-should-not-be-used")
	overrideAnthropicEndpoints(t, ts.srv.URL)

	tokenPath := filepath.Join(t.TempDir(), "anthropic-oauth.json")
	mgr := NewAnthropicOAuthManager(tokenPath, ts.srv.Client())

	st, err := mgr.Start(AnthropicLoginBrowser)
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	authURL, err := url.Parse(st.URL)
	if err != nil {
		t.Fatalf("parse authorize URL: %v", err)
	}
	redirect, err := url.Parse(authURL.Query().Get("redirect_uri"))
	if err != nil {
		t.Fatalf("parse redirect_uri: %v", err)
	}
	port := redirect.Port()

	cbURL := fmt.Sprintf("http://127.0.0.1:%s%s?code=the-code&state=not-the-verifier", port, anthropicCallbackPath)
	req, err := http.NewRequest(http.MethodGet, cbURL, nil)
	if err != nil {
		t.Fatalf("build callback request: %v", err)
	}
	req.Host = "localhost:" + port
	res, err := ts.srv.Client().Do(req)
	if err != nil {
		t.Fatalf("callback: %v", err)
	}
	res.Body.Close()

	final := mgr.Status()
	if final.State != AnthropicSignInStateFailed {
		t.Fatalf("state = %q, want failed", final.State)
	}
	if final.Error == "" {
		t.Fatal("a failed sign-in must carry an error")
	}
	if mgr.SignedIn() {
		t.Fatal("a rejected state must not sign in")
	}
	if _, err := os.Stat(tokenPath); !os.IsNotExist(err) {
		t.Fatalf("no token file may be written, stat err = %v", err)
	}
	if got := atomic.LoadInt32(&ts.hits); got != 0 {
		t.Fatalf("token endpoint hits = %d, want 0", got)
	}
}

func TestAnthropicCallbackRejectsForeignHost(t *testing.T) {
	ts := newAnthropicTokenServer(t, "sk-ant-oat-should-not-be-used")
	overrideAnthropicEndpoints(t, ts.srv.URL)

	mgr := NewAnthropicOAuthManager(filepath.Join(t.TempDir(), "anthropic-oauth.json"), ts.srv.Client())
	st, err := mgr.Start(AnthropicLoginBrowser)
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	authURL, err := url.Parse(st.URL)
	if err != nil {
		t.Fatalf("parse authorize URL: %v", err)
	}
	redirect, err := url.Parse(authURL.Query().Get("redirect_uri"))
	if err != nil {
		t.Fatalf("parse redirect_uri: %v", err)
	}
	port := redirect.Port()

	cbURL := fmt.Sprintf("http://127.0.0.1:%s%s?code=the-code&state=anything", port, anthropicCallbackPath)
	req, err := http.NewRequest(http.MethodGet, cbURL, nil)
	if err != nil {
		t.Fatalf("build callback request: %v", err)
	}
	req.Host = "attacker.example:" + port // not this machine
	res, err := ts.srv.Client().Do(req)
	if err != nil {
		t.Fatalf("callback: %v", err)
	}
	res.Body.Close()
	if res.StatusCode != http.StatusNotFound {
		t.Fatalf("status = %d, want 404 for a foreign host", res.StatusCode)
	}
	if mgr.Status().State != AnthropicSignInStateWaiting {
		t.Fatalf("a rejected callback must leave the sign-in waiting, got %q", mgr.Status().State)
	}
	mgr.Cancel()
}

func TestAnthropicCopyCodeSignInCompletes(t *testing.T) {
	const wantToken = "sk-ant-oat-copy-code"
	ts := newAnthropicTokenServer(t, wantToken)
	prevURL := anthropicTokenURL
	anthropicTokenURL = ts.srv.URL
	t.Cleanup(func() { anthropicTokenURL = prevURL })

	tokenPath := filepath.Join(t.TempDir(), "anthropic-oauth.json")
	mgr := NewAnthropicOAuthManager(tokenPath, ts.srv.Client())

	st, err := mgr.Start(AnthropicLoginCopyCode)
	if err != nil {
		t.Fatalf("Start: %v", err)
	}
	if !st.Manual {
		t.Fatal("copy_code sign-in must be manual")
	}
	authURL, err := url.Parse(st.URL)
	if err != nil {
		t.Fatalf("parse authorize URL: %v", err)
	}
	if got := authURL.Query().Get("redirect_uri"); got != anthropicCopyCodeRedirectURI {
		t.Fatalf("redirect_uri = %q, want %q", got, anthropicCopyCodeRedirectURI)
	}
	state := authURL.Query().Get("state")

	// Anthropic shows the code on the page as "code#state"; that is what the
	// user pastes back.
	final, err := mgr.SubmitCode(context.Background(), "the-code#"+state)
	if err != nil {
		t.Fatalf("SubmitCode: %v", err)
	}
	if final.State != AnthropicSignInStateDone {
		t.Fatalf("state = %q (%s), want done", final.State, final.Error)
	}

	tok, err := mgr.AccessToken(context.Background())
	if err != nil {
		t.Fatalf("AccessToken: %v", err)
	}
	if tok != wantToken {
		t.Fatalf("AccessToken = %q, want %q", tok, wantToken)
	}

	body := ts.bodyAt(0)
	if body["redirect_uri"] != anthropicCopyCodeRedirectURI {
		t.Errorf("token request redirect_uri = %q, want %q", body["redirect_uri"], anthropicCopyCodeRedirectURI)
	}
	if body["code"] != "the-code" {
		t.Errorf("token request code = %q, want the-code", body["code"])
	}
}

func TestAnthropicSubmitCodeWithoutSignIn(t *testing.T) {
	mgr := NewAnthropicOAuthManager(filepath.Join(t.TempDir(), "anthropic-oauth.json"), nil)

	_, err := mgr.SubmitCode(context.Background(), "the-code#the-state")
	if err == nil {
		t.Fatal("SubmitCode must fail when no sign-in is waiting")
	}
	if !strings.Contains(err.Error(), "start one first") {
		t.Fatalf("error = %q, want it to say to start a sign-in first", err.Error())
	}
}

func TestAnthropicSubmitCodeRejectsEmptyCode(t *testing.T) {
	mgr := NewAnthropicOAuthManager(filepath.Join(t.TempDir(), "anthropic-oauth.json"), nil)
	if _, err := mgr.Start(AnthropicLoginCopyCode); err != nil {
		t.Fatalf("Start: %v", err)
	}
	t.Cleanup(func() { mgr.Cancel() })

	if _, err := mgr.SubmitCode(context.Background(), "   "); err == nil {
		t.Fatal("SubmitCode must reject an empty code")
	}
}

func TestAnthropicStartRejectsUnknownMethodAndBusySignIn(t *testing.T) {
	mgr := NewAnthropicOAuthManager(filepath.Join(t.TempDir(), "anthropic-oauth.json"), nil)

	if _, err := mgr.Start("telepathy"); err == nil {
		t.Fatal("Start must reject an unknown method")
	}

	if _, err := mgr.Start(AnthropicLoginCopyCode); err != nil {
		t.Fatalf("Start: %v", err)
	}
	t.Cleanup(func() { mgr.Cancel() })

	if _, err := mgr.Start(AnthropicLoginCopyCode); !errors.Is(err, ErrAnthropicSignInBusy) {
		t.Fatalf("second Start error = %v, want ErrAnthropicSignInBusy", err)
	}
}

func TestAnthropicCancelEndsWaitingSignIn(t *testing.T) {
	mgr := NewAnthropicOAuthManager(filepath.Join(t.TempDir(), "anthropic-oauth.json"), nil)
	if _, err := mgr.Start(AnthropicLoginCopyCode); err != nil {
		t.Fatalf("Start: %v", err)
	}

	st := mgr.Cancel()
	if st.State != AnthropicSignInStateCanceled {
		t.Fatalf("state after Cancel = %q, want canceled", st.State)
	}
	if _, err := mgr.SubmitCode(context.Background(), "code#state"); err == nil {
		t.Fatal("SubmitCode must fail after Cancel")
	}
}

func TestAnthropicAccessTokenRefreshesOnceForConcurrentCallers(t *testing.T) {
	const wantToken = "sk-ant-oat-refreshed"
	ts := newAnthropicTokenServer(t, wantToken)
	prevURL := anthropicTokenURL
	anthropicTokenURL = ts.srv.URL
	t.Cleanup(func() { anthropicTokenURL = prevURL })

	tokenPath := filepath.Join(t.TempDir(), "anthropic-oauth.json")
	writeAnthropicTokenFile(t, tokenPath, anthropicToken{
		AccessToken:  "sk-ant-oat-expired",
		RefreshToken: "refresh-1",
		ExpiresAt:    time.Now().Add(-time.Hour).UTC(),
		UpdatedAt:    time.Now().Add(-2 * time.Hour).UTC(),
	})
	mgr := NewAnthropicOAuthManager(tokenPath, ts.srv.Client())

	const callers = 8
	tokens := make([]string, callers)
	errs := make([]error, callers)
	var wg sync.WaitGroup
	start := make(chan struct{})
	for i := 0; i < callers; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			<-start
			tokens[i], errs[i] = mgr.AccessToken(context.Background())
		}(i)
	}
	close(start)
	wg.Wait()

	for i := 0; i < callers; i++ {
		if errs[i] != nil {
			t.Fatalf("caller %d: %v", i, errs[i])
		}
		if tokens[i] != wantToken {
			t.Fatalf("caller %d token = %q, want %q", i, tokens[i], wantToken)
		}
	}
	if hits := atomic.LoadInt32(&ts.hits); hits != 1 {
		t.Fatalf("token endpoint hits = %d, want exactly 1 refresh", hits)
	}
	body := ts.bodyAt(0)
	if body["grant_type"] != "refresh_token" {
		t.Errorf("grant_type = %q, want refresh_token", body["grant_type"])
	}
	if body["refresh_token"] != "refresh-1" {
		t.Errorf("refresh_token = %q, want refresh-1", body["refresh_token"])
	}

	// The rotated token replaced the expired one on disk.
	mgr2 := NewAnthropicOAuthManager(tokenPath, ts.srv.Client())
	tok, err := mgr2.AccessToken(context.Background())
	if err != nil {
		t.Fatalf("AccessToken on a fresh manager: %v", err)
	}
	if tok != wantToken {
		t.Fatalf("saved token = %q, want %q", tok, wantToken)
	}
	if hits := atomic.LoadInt32(&ts.hits); hits != 1 {
		t.Fatalf("a still-valid token must not refresh again, hits = %d", hits)
	}
}

func TestAnthropicAccessTokenWithoutSignIn(t *testing.T) {
	mgr := NewAnthropicOAuthManager(filepath.Join(t.TempDir(), "anthropic-oauth.json"), nil)

	_, err := mgr.AccessToken(context.Background())
	if err == nil {
		t.Fatal("AccessToken must fail when nothing is signed in")
	}
	if !strings.Contains(err.Error(), "anthropic login") {
		t.Fatalf("error = %q, want it to point at `agy-byom anthropic login`", err.Error())
	}
}

func TestAnthropicAccessTokenExpiredWithoutRefreshToken(t *testing.T) {
	tokenPath := filepath.Join(t.TempDir(), "anthropic-oauth.json")
	writeAnthropicTokenFile(t, tokenPath, anthropicToken{
		AccessToken: "sk-ant-oat-expired",
		ExpiresAt:   time.Now().Add(-time.Hour).UTC(),
	})
	mgr := NewAnthropicOAuthManager(tokenPath, nil)

	_, err := mgr.AccessToken(context.Background())
	if err == nil {
		t.Fatal("an expired token with no refresh token must not be returned")
	}
	if !strings.Contains(err.Error(), "sign in again") {
		t.Fatalf("error = %q, want it to ask for a new sign-in", err.Error())
	}
}

func TestAnthropicSignOutRemovesToken(t *testing.T) {
	tokenPath := filepath.Join(t.TempDir(), "anthropic-oauth.json")
	writeAnthropicTokenFile(t, tokenPath, anthropicToken{
		AccessToken: "sk-ant-oat-live",
		ExpiresAt:   time.Now().Add(time.Hour).UTC(),
	})
	mgr := NewAnthropicOAuthManager(tokenPath, nil)
	if !mgr.SignedIn() {
		t.Fatal("SignedIn must be true before SignOut")
	}

	if err := mgr.SignOut(); err != nil {
		t.Fatalf("SignOut: %v", err)
	}
	if mgr.SignedIn() {
		t.Fatal("SignedIn must be false after SignOut")
	}
	if _, err := os.Stat(tokenPath); !os.IsNotExist(err) {
		t.Fatalf("token file must be gone, stat err = %v", err)
	}
	if summary := mgr.Summary(); summary.SignedIn {
		t.Fatal("Summary must report signed out")
	}
	// Signing out twice is not an error.
	if err := mgr.SignOut(); err != nil {
		t.Fatalf("second SignOut: %v", err)
	}
}

func TestApplyAnthropicOAuthHeaders(t *testing.T) {
	req, err := http.NewRequest(http.MethodPost, "https://api.anthropic.com/v1/messages", nil)
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	// applyProviderAuth leaves an x-api-key behind for non-bearer auth types;
	// a subscription request must not carry one.
	req.Header.Set("x-api-key", "sk-ant-api03-should-be-removed")
	req.Header.Set("anthropic-beta", "foo")

	ApplyAnthropicOAuthHeaders(req, "sk-ant-oat-test")

	if got := req.Header.Get("x-api-key"); got != "" {
		t.Fatalf("x-api-key = %q, want it removed", got)
	}
	if got := req.Header.Get("Authorization"); got != "Bearer sk-ant-oat-test" {
		t.Fatalf("Authorization = %q, want %q", got, "Bearer sk-ant-oat-test")
	}
	if got := req.Header.Get("anthropic-dangerous-direct-browser-access"); got != "true" {
		t.Fatalf("anthropic-dangerous-direct-browser-access = %q, want true", got)
	}
	if got := req.Header.Get("User-Agent"); got != "claude-cli/"+AnthropicClaudeCodeVersion {
		t.Fatalf("User-Agent = %q, want claude-cli/%s", got, AnthropicClaudeCodeVersion)
	}
	if got := req.Header.Get("x-app"); got != "cli" {
		t.Fatalf("x-app = %q, want cli", got)
	}

	betas := strings.Split(req.Header.Get("anthropic-beta"), ",")
	want := []string{"foo", "claude-code-20250219", "oauth-2025-04-20"}
	if len(betas) != len(want) {
		t.Fatalf("anthropic-beta = %v, want %v", betas, want)
	}
	seen := map[string]bool{}
	for _, b := range betas {
		b = strings.TrimSpace(b)
		if seen[b] {
			t.Fatalf("anthropic-beta repeats %q: %v", b, betas)
		}
		seen[b] = true
	}
	for _, w := range want {
		if !seen[w] {
			t.Fatalf("anthropic-beta = %v, missing %q", betas, w)
		}
	}

	// Applying twice must not duplicate anything.
	ApplyAnthropicOAuthHeaders(req, "sk-ant-oat-test")
	if got := req.Header.Get("anthropic-beta"); strings.Count(got, "oauth-2025-04-20") != 1 {
		t.Fatalf("anthropic-beta = %q after a second call, want each feature once", got)
	}
}

func TestApplyAnthropicOAuthHeadersIgnoresEmptyInput(t *testing.T) {
	req, err := http.NewRequest(http.MethodPost, "https://api.anthropic.com/v1/messages", nil)
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	req.Header.Set("x-api-key", "keep-me")

	ApplyAnthropicOAuthHeaders(req, "   ")

	if got := req.Header.Get("x-api-key"); got != "keep-me" {
		t.Fatalf("x-api-key = %q, want it untouched when no token is given", got)
	}
	if got := req.Header.Get("Authorization"); got != "" {
		t.Fatalf("Authorization = %q, want none when no token is given", got)
	}
}

func TestIsAnthropicOAuthToken(t *testing.T) {
	cases := map[string]bool{
		"sk-ant-oat01-abc":     true,
		"  sk-ant-oat01-abc  ": true,
		"sk-ant-api03-abc":     false,
		"":                     false,
		"   ":                  false,
		"plain-key":            false,
	}
	for input, want := range cases {
		if got := IsAnthropicOAuthToken(input); got != want {
			t.Errorf("IsAnthropicOAuthToken(%q) = %v, want %v", input, got, want)
		}
	}
}

func TestAnthropicAuthorizeURLUsesPKCE(t *testing.T) {
	const redirect = "http://localhost:53692/callback"
	const verifier = "a-verifier"
	raw := anthropicAuthorizeURLFor(redirect, verifier)

	u, err := url.Parse(raw)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	q := u.Query()
	if got := q.Get("redirect_uri"); got != redirect {
		t.Errorf("redirect_uri = %q, want %q", got, redirect)
	}
	if got := q.Get("code_challenge"); got != anthropicPKCE(verifier) {
		t.Errorf("code_challenge = %q, want the S256 digest of the verifier", got)
	}
	if got := q.Get("state"); got != verifier {
		t.Errorf("state = %q, want the verifier", got)
	}
	if got := q.Get("scope"); got != anthropicOAuthScopes {
		t.Errorf("scope = %q, want %q", got, anthropicOAuthScopes)
	}
	if got := q.Get("response_type"); got != "code" {
		t.Errorf("response_type = %q, want code", got)
	}
}

func TestAnthropicDefaultModels(t *testing.T) {
	models := AnthropicDefaultModels()
	if len(models) == 0 {
		t.Fatal("AnthropicDefaultModels must list at least one model")
	}
	seen := map[string]bool{}
	for _, m := range models {
		if m.ID == "" || m.Name == "" {
			t.Fatalf("model %+v must carry an id and a name", m)
		}
		if seen[m.ID] {
			t.Fatalf("model %q is listed twice", m.ID)
		}
		seen[m.ID] = true
		if m.ContextWindow <= 0 || m.MaxTokens <= 0 {
			t.Fatalf("model %q must carry a context window and a max output", m.ID)
		}
		if len(m.Inputs) == 0 {
			t.Fatalf("model %q must list its inputs", m.ID)
		}
		if len(m.Efforts) == 0 || m.DefaultEffort == "" {
			t.Fatalf("model %q must list efforts and defaultEffort", m.ID)
		}
	}
}

func TestAnthropicFetchModelsPaginatesAndParsesCapabilities(t *testing.T) {
	var requests []http.Header
	var queries []url.Values

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			http.Error(w, "unexpected path "+r.URL.Path, http.StatusNotFound)
			return
		}
		requests = append(requests, r.Header.Clone())
		q := r.URL.Query()
		queries = append(queries, q)
		w.Header().Set("Content-Type", "application/json")
		if q.Get("after_id") == "" {
			_, _ = w.Write([]byte(`{
				"data": [{
					"id": "claude-opus-5-5",
					"display_name": "Claude Opus 5.5",
					"max_input_tokens": 1000000,
					"max_tokens": 128000,
					"capabilities": {
						"image_input": {"supported": true},
						"thinking": {"supported": true, "types": {"adaptive": {"supported": true}, "enabled": {"supported": false}}},
						"effort": {"supported": true, "low": {"supported": true}, "medium": {"supported": true}, "high": {"supported": true}, "xhigh": {"supported": true}, "max": {"supported": true}}
					}
				}],
				"has_more": true,
				"last_id": "claude-opus-5-5"
			}`))
			return
		}
		_, _ = w.Write([]byte(`{
			"data": [{
				"id": "claude-haiku-4-5-20251001",
				"display_name": "Claude Haiku 4.5",
				"max_input_tokens": 200000,
				"max_tokens": 64000,
				"capabilities": {
					"image_input": {"supported": false},
					"thinking": {"supported": true, "types": {"adaptive": {"supported": false}, "enabled": {"supported": true}}},
					"effort": {"supported": false}
				}
			}],
			"has_more": false,
			"last_id": "claude-haiku-4-5-20251001"
		}`))
	}))
	defer srv.Close()

	tokenPath := filepath.Join(t.TempDir(), "anthropic-oauth.json")
	writeAnthropicTokenFile(t, tokenPath, anthropicToken{
		AccessToken:  "sk-ant-oat-models-test",
		RefreshToken: "refresh-token",
		ExpiresAt:    time.Now().Add(time.Hour),
		UpdatedAt:    time.Now(),
	})

	mgr := NewAnthropicOAuthManager(tokenPath, srv.Client())
	models, endpoint, err := mgr.FetchModels(context.Background(), srv.URL+"/v1")
	if err != nil {
		t.Fatalf("FetchModels: %v", err)
	}
	if endpoint != srv.URL+"/v1/models" {
		t.Fatalf("endpoint = %q, want %q", endpoint, srv.URL+"/v1/models")
	}
	if len(requests) != 2 {
		t.Fatalf("expected 2 paginated requests, got %d", len(requests))
	}
	if got := queries[1].Get("after_id"); got != "claude-opus-5-5" {
		t.Fatalf("page 2 after_id = %q, want claude-opus-5-5", got)
	}
	for i, h := range requests {
		if got := h.Get("Authorization"); got != "Bearer sk-ant-oat-models-test" {
			t.Fatalf("req %d Authorization = %q", i, got)
		}
		if got := h.Get("anthropic-version"); got != anthropicAPIVersion {
			t.Fatalf("req %d anthropic-version = %q, want %q", i, got, anthropicAPIVersion)
		}
		if got := h.Get("x-api-key"); got != "" {
			t.Fatalf("req %d must not carry x-api-key, got %q", i, got)
		}
		if got := h.Get("x-app"); got != "cli" {
			t.Fatalf("req %d x-app = %q, want cli", i, got)
		}
	}
	if len(models) != 2 {
		t.Fatalf("got %d models, want 2", len(models))
	}
	m0 := models[0]
	if m0.ID != "claude-opus-5-5" || m0.ContextWindow != 1000000 || m0.MaxTokens != 128000 {
		t.Fatalf("unexpected model[0]: %+v", m0)
	}
	if strings.Join(m0.Efforts, ",") != "low,medium,high,xhigh,max" || m0.DefaultEffort != "medium" {
		t.Fatalf("model[0] efforts = %v default=%q", m0.Efforts, m0.DefaultEffort)
	}
	if m0.ThinkingMode != "anthropic-adaptive" {
		t.Fatalf("model[0] thinkingMode = %q", m0.ThinkingMode)
	}
	m1 := models[1]
	if m1.ID != "claude-haiku-4-5-20251001" || len(m1.Inputs) != 1 || m1.Inputs[0] != "text" {
		t.Fatalf("unexpected model[1]: %+v", m1)
	}
	if m1.ThinkingMode != "enabled" {
		t.Fatalf("model[1] thinkingMode = %q, want enabled", m1.ThinkingMode)
	}
}

func TestAnthropicFetchModelsRefreshesOn401(t *testing.T) {
	ts := newAnthropicTokenServer(t, "sk-ant-oat-refreshed")
	overrideAnthropicEndpoints(t, ts.srv.URL)

	var authHeaders []string
	modelsSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		authHeaders = append(authHeaders, r.Header.Get("Authorization"))
		if r.Header.Get("Authorization") == "Bearer sk-ant-oat-stale" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"claude-fable-5-2","display_name":"Claude Fable 5.2","max_input_tokens":1000000,"max_tokens":128000}],"has_more":false}`))
	}))
	defer modelsSrv.Close()

	tokenPath := filepath.Join(t.TempDir(), "anthropic-oauth.json")
	writeAnthropicTokenFile(t, tokenPath, anthropicToken{
		AccessToken:  "sk-ant-oat-stale",
		RefreshToken: "refresh-secret",
		ExpiresAt:    time.Now().Add(time.Hour),
		UpdatedAt:    time.Now(),
	})

	mgr := NewAnthropicOAuthManager(tokenPath, modelsSrv.Client())
	models, _, err := mgr.FetchModels(context.Background(), modelsSrv.URL)
	if err != nil {
		t.Fatalf("FetchModels after 401 refresh: %v", err)
	}
	if len(models) != 1 || models[0].ID != "claude-fable-5-2" {
		t.Fatalf("unexpected models after refresh: %+v", models)
	}
	if len(authHeaders) != 2 || authHeaders[0] != "Bearer sk-ant-oat-stale" || authHeaders[1] != "Bearer sk-ant-oat-refreshed" {
		t.Fatalf("unexpected auth attempts: %v", authHeaders)
	}
}

package server

// Tests for Claude Pro/Max subscription sign-in: what the proxy sends upstream
// when a provider rides on the stored subscription token, and what the admin
// endpoints behind BYOM Studio's Anthropic card report.

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"agy-byom/internal/auth"
	"agy-byom/internal/config"
	"agy-byom/internal/protocol"
	"agy-byom/internal/telemetry"
)

// anthropicOAuthTokenPath mirrors where the server keeps the sign-in: beside
// config.json inside the config directory.
func anthropicOAuthTokenPath(dir string) string {
	return filepath.Join(dir, "anthropic-oauth.json")
}

// seedAnthropicOAuthToken writes the token file the auth manager reads, in the
// same shape its own save() produces.
func seedAnthropicOAuthToken(t *testing.T, dir, accessToken string, expiresAt time.Time) string {
	t.Helper()
	path := anthropicOAuthTokenPath(dir)
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	payload := map[string]string{
		"accessToken":  accessToken,
		"refreshToken": "refresh-test-token",
		"expiresAt":    expiresAt.UTC().Format(time.RFC3339),
		"updatedAt":    time.Now().UTC().Format(time.RFC3339),
	}
	body, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		t.Fatalf("marshal token: %v", err)
	}
	if err := os.WriteFile(path, append(body, '\n'), 0o600); err != nil {
		t.Fatalf("WriteFile(%s): %v", path, err)
	}
	return path
}

// newAnthropicOAuthTestServer builds a server over a temporary config with the
// given providers already saved.
func newAnthropicOAuthTestServer(t *testing.T, dir string, providers []config.ProviderConfig) *Server {
	t.Helper()
	store, err := config.NewStore(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	cfg := store.Get()
	cfg.Providers = providers
	if err := store.Save(cfg); err != nil {
		t.Fatalf("Save: %v", err)
	}
	return New(store, telemetry.NewStore(filepath.Join(dir, "data")))
}

// anthropicUpstreamCall is one recorded request to the fake Messages endpoint.
type anthropicUpstreamCall struct {
	headers http.Header
	request protocol.AnthropicRequest
}

func TestAnthropicOAuthProxyCarriesSubscriptionIdentity(t *testing.T) {
	dir := t.TempDir()
	seedAnthropicOAuthToken(t, dir, "sk-ant-oat-proxy-test", time.Now().Add(time.Hour))

	var mu sync.Mutex
	var calls []anthropicUpstreamCall

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/messages" {
			http.Error(w, "unexpected path "+r.URL.Path, http.StatusNotFound)
			return
		}
		var req protocol.AnthropicRequest
		body, _ := io.ReadAll(io.LimitReader(r.Body, 4<<20))
		if err := json.Unmarshal(body, &req); err != nil {
			http.Error(w, "bad request body: "+err.Error(), http.StatusBadRequest)
			return
		}
		mu.Lock()
		calls = append(calls, anthropicUpstreamCall{headers: r.Header.Clone(), request: req})
		mu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(protocol.AnthropicResponse{
			ID: "msg_oauth", Type: "message", Role: "assistant", Model: req.Model,
			StopReason: "end_turn",
			Content:    []protocol.AnthropicContentBlock{{Type: "text", Text: "subscription reply"}},
			Usage:      protocol.AnthropicUsage{InputTokens: 5, OutputTokens: 2},
		})
	}))
	defer upstream.Close()

	srv := newAnthropicOAuthTestServer(t, dir, []config.ProviderConfig{{
		ID: "anthropic-sub", Name: "Anthropic (Claude Pro/Max)", Enabled: true,
		API: "anthropic-messages", BaseURL: upstream.URL,
		AuthType: auth.AnthropicOAuthAuthType,
		Models: []config.ModelConfig{{
			ID: "claude-sonnet-4-5", Alias: "claude-sonnet-4-5", Name: "Claude Sonnet 4.5",
			Enabled: true, Inputs: []string{"text", "image"}, Reasoning: true,
			ContextWindow: 200000, MaxTokens: 64000, SupportsTools: true,
		}},
	}})
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	res, err := http.Post(ts.URL+"/models/claude-sonnet-4-5:generateContent", "application/json",
		strings.NewReader(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`))
	if err != nil {
		t.Fatalf("proxy post: %v", err)
	}
	resBody, _ := io.ReadAll(res.Body)
	res.Body.Close()
	if res.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 from proxy, got %d: %s", res.StatusCode, string(resBody))
	}
	if got := res.Header.Get("X-BYOM-Provider"); got != "anthropic-sub" {
		t.Fatalf("expected route to the subscription provider, got X-BYOM-Provider=%q", got)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(calls) != 1 {
		t.Fatalf("expected exactly 1 upstream call, got %d", len(calls))
	}
	call := calls[0]
	h := call.headers

	// A subscription token is a bearer credential; a leftover x-api-key would
	// make Anthropic read the call as a Console API request.
	if key := h.Get("x-api-key"); key != "" {
		t.Fatalf("x-api-key must be cleared for a subscription token, got %q", key)
	}
	if got := h.Get("Authorization"); got != "Bearer sk-ant-oat-proxy-test" {
		t.Fatalf("Authorization = %q, want the stored access token", got)
	}
	if got := h.Get("x-app"); got != "cli" {
		t.Fatalf("x-app = %q, want cli", got)
	}
	if got := h.Get("User-Agent"); got != "claude-cli/"+auth.AnthropicClaudeCodeVersion {
		t.Fatalf("User-Agent = %q, want claude-cli/%s", got, auth.AnthropicClaudeCodeVersion)
	}
	if got := h.Get("anthropic-dangerous-direct-browser-access"); got != "true" {
		t.Fatalf("anthropic-dangerous-direct-browser-access = %q, want true", got)
	}
	beta := h.Get("anthropic-beta")
	for _, want := range []string{"claude-code-20250219", "oauth-2025-04-20"} {
		if !strings.Contains(beta, want) {
			t.Fatalf("anthropic-beta = %q, missing %q", beta, want)
		}
	}

	// Claude Code's own system prompt has to lead the system blocks.
	if len(call.request.System) == 0 {
		t.Fatal("expected at least one system block upstream, got none")
	}
	if got := call.request.System[0].Text; got != auth.AnthropicClaudeCodeSystemPrefix {
		t.Fatalf("system[0].text = %q, want the Claude Code prefix %q", got, auth.AnthropicClaudeCodeSystemPrefix)
	}
	if call.request.Model != "claude-sonnet-4-5" {
		t.Fatalf("upstream model = %q, want claude-sonnet-4-5", call.request.Model)
	}
}

func TestAnthropicOAuthAdminEndpoints(t *testing.T) {
	dir := t.TempDir()
	srv := newAnthropicOAuthTestServer(t, dir, nil)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	doJSON := func(method, path, body string) (int, string) {
		t.Helper()
		var reader io.Reader
		if body != "" {
			reader = strings.NewReader(body)
		}
		req, err := http.NewRequest(method, ts.URL+path, reader)
		if err != nil {
			t.Fatalf("NewRequest(%s %s): %v", method, path, err)
		}
		if body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		res, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("%s %s: %v", method, path, err)
		}
		defer res.Body.Close()
		out, _ := io.ReadAll(res.Body)
		return res.StatusCode, string(out)
	}

	// 1. Start a manual (copy-the-code) sign-in.
	status, body := doJSON(http.MethodPost, "/api/v1/anthropic/signin", `{"method":"copy_code"}`)
	if status != http.StatusOK {
		t.Fatalf("signin start status = %d, want 200: %s", status, body)
	}
	var startResp struct {
		OK     bool                       `json:"ok"`
		Status auth.AnthropicSignInStatus `json:"status"`
	}
	if err := json.Unmarshal([]byte(body), &startResp); err != nil {
		t.Fatalf("decode signin start: %v (body %s)", err, body)
	}
	if !startResp.OK {
		t.Fatalf("signin start ok = false: %s", body)
	}
	if startResp.Status.State != auth.AnthropicSignInStateWaiting {
		t.Fatalf("signin state = %q, want %q", startResp.Status.State, auth.AnthropicSignInStateWaiting)
	}
	if !startResp.Status.Manual {
		t.Fatal("copy_code sign-in must be marked manual so the UI shows the paste box")
	}
	if strings.TrimSpace(startResp.Status.URL) == "" {
		t.Fatal("signin start returned no authorize URL")
	}

	// 2. A second start while one is waiting is refused, not silently restarted.
	status, body = doJSON(http.MethodPost, "/api/v1/anthropic/signin", `{"method":"copy_code"}`)
	if status != http.StatusConflict {
		t.Fatalf("second signin start status = %d, want 409: %s", status, body)
	}

	// 3. Status reports the flow and the (empty) account without leaking tokens.
	status, body = doJSON(http.MethodGet, "/api/v1/anthropic/signin/status", "")
	if status != http.StatusOK {
		t.Fatalf("signin status = %d, want 200: %s", status, body)
	}
	var statusResp struct {
		OK      bool                       `json:"ok"`
		Status  auth.AnthropicSignInStatus `json:"status"`
		Account auth.AnthropicTokenSummary `json:"account"`
	}
	if err := json.Unmarshal([]byte(body), &statusResp); err != nil {
		t.Fatalf("decode signin status: %v (body %s)", err, body)
	}
	if !statusResp.OK || statusResp.Status.State != auth.AnthropicSignInStateWaiting {
		t.Fatalf("unexpected status payload: %s", body)
	}
	if statusResp.Account.SignedIn {
		t.Fatal("account must not report signed in before a token exists")
	}
	if strings.Contains(body, "refresh-test-token") || strings.Contains(body, "accessToken") {
		t.Fatalf("admin status must never expose tokens: %s", body)
	}

	// 4. Cancel ends the waiting flow.
	status, body = doJSON(http.MethodPost, "/api/v1/anthropic/signin/cancel", "")
	if status != http.StatusOK {
		t.Fatalf("signin cancel status = %d, want 200: %s", status, body)
	}
	var cancelResp struct {
		OK     bool                       `json:"ok"`
		Status auth.AnthropicSignInStatus `json:"status"`
	}
	if err := json.Unmarshal([]byte(body), &cancelResp); err != nil {
		t.Fatalf("decode signin cancel: %v (body %s)", err, body)
	}
	if cancelResp.Status.State != auth.AnthropicSignInStateCanceled {
		t.Fatalf("signin state = %q, want %q", cancelResp.Status.State, auth.AnthropicSignInStateCanceled)
	}

	// 5. With a token on disk the account reports signed in, still without tokens.
	seedAnthropicOAuthToken(t, dir, "sk-ant-oat-admin-test", time.Now().Add(2*time.Hour))
	status, body = doJSON(http.MethodGet, "/api/v1/anthropic/signin/status", "")
	if status != http.StatusOK {
		t.Fatalf("signin status after seed = %d, want 200: %s", status, body)
	}
	if err := json.Unmarshal([]byte(body), &statusResp); err != nil {
		t.Fatalf("decode signin status after seed: %v (body %s)", err, body)
	}
	if !statusResp.Account.SignedIn {
		t.Fatalf("account should report signed in once a token exists: %s", body)
	}
	if strings.Contains(body, "sk-ant-oat-admin-test") {
		t.Fatalf("admin status leaked the raw access token: %s", body)
	}

	// 6. Adding the catalog fetches live models from /v1/models and saves an
	// anthropic-oauth provider.
	modelsSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			http.Error(w, "unexpected path "+r.URL.Path, http.StatusNotFound)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"data": [
				{
					"id": "claude-fable-5-2",
					"display_name": "Claude Fable 5.2",
					"max_input_tokens": 1000000,
					"max_tokens": 128000,
					"capabilities": {
						"image_input": {"supported": true},
						"thinking": {"supported": true, "types": {"adaptive": {"supported": true}}},
						"effort": {"supported": true, "low": {"supported": true}, "medium": {"supported": true}, "high": {"supported": true}, "xhigh": {"supported": true}, "max": {"supported": true}}
					}
				},
				{
					"id": "claude-opus-5-5",
					"display_name": "Claude Opus 5.5",
					"max_input_tokens": 1000000,
					"max_tokens": 128000
				},
				{
					"id": "claude-sonnet-4-5",
					"display_name": "Claude Sonnet 4.5",
					"max_input_tokens": 1000000,
					"max_tokens": 64000
				}
			],
			"has_more": false
		}`))
	}))
	defer modelsSrv.Close()
	srv.AnthropicOAuth().SetModelsBaseURL(modelsSrv.URL)

	status, body = doJSON(http.MethodPost, "/api/v1/anthropic/models", `{"add":true}`)
	if status != http.StatusOK {
		t.Fatalf("anthropic models status = %d, want 200: %s", status, body)
	}
	var modelsResp struct {
		OK       bool                  `json:"ok"`
		Error    string                `json:"error"`
		Provider config.ProviderConfig `json:"provider"`
	}
	if err := json.Unmarshal([]byte(body), &modelsResp); err != nil {
		t.Fatalf("decode anthropic models: %v (body %s)", err, body)
	}
	if !modelsResp.OK {
		t.Fatalf("anthropic models ok = false: %s", body)
	}
	if modelsResp.Provider.ID != anthropicOAuthProviderID {
		t.Fatalf("provider id = %q, want %q", modelsResp.Provider.ID, anthropicOAuthProviderID)
	}

	saved := srv.store.Get()
	idx := -1
	for i := range saved.Providers {
		if saved.Providers[i].ID == anthropicOAuthProviderID {
			idx = i
			break
		}
	}
	if idx < 0 {
		t.Fatalf("provider %q was not saved; providers=%+v", anthropicOAuthProviderID, saved.Providers)
	}
	prov := saved.Providers[idx]
	if prov.AuthType != auth.AnthropicOAuthAuthType {
		t.Fatalf("saved authType = %q, want %q", prov.AuthType, auth.AnthropicOAuthAuthType)
	}
	if prov.API != "anthropic-messages" {
		t.Fatalf("saved api = %q, want anthropic-messages", prov.API)
	}
	if !prov.APIKey.IsEmpty() {
		t.Fatal("a subscription provider must not store an api key")
	}
	if prov.BaseURL != "https://api.anthropic.com" {
		t.Fatalf("saved baseUrl = %q, want https://api.anthropic.com", prov.BaseURL)
	}
	modelsByID := make(map[string]config.ModelConfig, len(prov.Models))
	for _, m := range prov.Models {
		modelsByID[m.ID] = m
	}
	for _, wantID := range []string{"claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-4-5"} {
		if _, ok := modelsByID[wantID]; !ok {
			t.Fatalf("saved provider is missing %s; models=%v", wantID, modelsByID)
		}
	}
	fable := modelsByID["claude-fable-5-2"]
	if fable.ContextWindow != 1000000 || fable.MaxTokens != 128000 {
		t.Fatalf("claude-fable-5-2 capacities = (%d, %d), want (1000000, 128000)", fable.ContextWindow, fable.MaxTokens)
	}
	if strings.Join(fable.Thinking.Efforts, ",") != "low,medium,high,xhigh,max" {
		t.Fatalf("claude-fable-5-2 efforts = %v", fable.Thinking.Efforts)
	}

	// 6b. Generic provider model discovery (/api/v1/providers/models) also returns live
	// subscription models.
	status, body = doJSON(http.MethodPost, "/api/v1/providers/models", `{"providerId":"anthropic-sub","baseUrl":"`+modelsSrv.URL+`","api":"anthropic-messages","auth":"anthropic-oauth"}`)
	if status != http.StatusOK {
		t.Fatalf("discover models status = %d, want 200: %s", status, body)
	}
	var discoverResp struct {
		OK       bool   `json:"ok"`
		Endpoint string `json:"endpoint"`
		Models   []struct {
			ID               string   `json:"id"`
			ReasoningEfforts []string `json:"reasoningEfforts"`
		} `json:"models"`
	}
	if err := json.Unmarshal([]byte(body), &discoverResp); err != nil {
		t.Fatalf("decode discover models: %v (body %s)", err, body)
	}
	if !discoverResp.OK || len(discoverResp.Models) != 3 {
		t.Fatalf("unexpected discover response: %s", body)
	}
	if discoverResp.Endpoint != modelsSrv.URL+"/v1/models" {
		t.Fatalf("discover endpoint = %q", discoverResp.Endpoint)
	}

	// 7. Signing out forgets the token and the file.
	status, body = doJSON(http.MethodPost, "/api/v1/anthropic/signout", "")
	if status != http.StatusOK {
		t.Fatalf("signout status = %d, want 200: %s", status, body)
	}
	if srv.AnthropicOAuth().SignedIn() {
		t.Fatal("still signed in after signout")
	}
	if _, err := os.Stat(anthropicOAuthTokenPath(dir)); !os.IsNotExist(err) {
		t.Fatalf("token file still present after signout (err=%v)", err)
	}
}

func TestAnthropicOAuthConfigValidation(t *testing.T) {
	newConfig := func(baseURL string) config.Config {
		cfg := config.DefaultConfig()
		cfg.Providers = []config.ProviderConfig{{
			ID: "anthropic-sub", Name: "Anthropic (Claude Pro/Max)", Enabled: true,
			API:      "openai-compatible",
			BaseURL:  baseURL,
			AuthType: auth.AnthropicOAuthAuthType,
			Models: []config.ModelConfig{{
				ID: "claude-sonnet-4-5", Enabled: true,
			}},
		}}
		return cfg
	}

	// No apiKey, no base URL: the sign-in is the credential and Anthropic's own
	// endpoint is implied.
	cfg := newConfig("")
	if err := config.ValidateConfig(&cfg); err != nil {
		t.Fatalf("ValidateConfig rejected an anthropic-oauth provider: %v", err)
	}
	prov := cfg.Providers[0]
	if prov.API != "anthropic-messages" {
		t.Fatalf("api = %q, want anthropic-messages", prov.API)
	}
	if prov.BaseURL != "https://api.anthropic.com" {
		t.Fatalf("baseUrl = %q, want https://api.anthropic.com", prov.BaseURL)
	}
	if !prov.APIKey.IsEmpty() {
		t.Fatal("validation must not require an api key for anthropic-oauth")
	}

	// A user-supplied gateway URL is kept as-is.
	custom := newConfig("https://proxy.example.com")
	if err := config.ValidateConfig(&custom); err != nil {
		t.Fatalf("ValidateConfig rejected a custom anthropic-oauth base URL: %v", err)
	}
	if got := custom.Providers[0].BaseURL; got != "https://proxy.example.com" {
		t.Fatalf("baseUrl = %q, want the custom URL to be preserved", got)
	}
}

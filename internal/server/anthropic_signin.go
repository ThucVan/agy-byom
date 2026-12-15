package server

// The admin endpoints behind BYOM Studio's Anthropic card and
// `agy-byom anthropic ...`: start a Claude subscription sign-in, hand it a
// pasted code, watch it, cancel it, sign out, and turn the subscription into a
// provider with Claude's models.

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"agy-byom/internal/auth"
	"agy-byom/internal/config"
)

// anthropicOAuthProviderID is the provider a signed-in subscription adds when
// none exists yet.
const anthropicOAuthProviderID = "anthropic-sub"

func (s *Server) handleAnthropicSignInStart(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Method string `json:"method"`
	}
	_ = json.NewDecoder(io.LimitReader(r.Body, 16*1024)).Decode(&body)

	st, err := s.anthropicOAuth.Start(body.Method)
	if err != nil {
		status := http.StatusBadRequest
		if errors.Is(err, auth.ErrAnthropicSignInBusy) {
			status = http.StatusConflict
		}
		writeJSON(w, status, map[string]any{"ok": false, "error": err.Error(), "status": st})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "status": st})
}

func (s *Server) handleAnthropicSignInStatus(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":      true,
		"status":  s.anthropicOAuth.Status(),
		"account": s.anthropicOAuth.Summary(),
	})
}

// handleAnthropicSignInCode finishes a sign-in with the code (or redirect URL)
// the browser ended on, for a browser that cannot reach this machine.
func (s *Server) handleAnthropicSignInCode(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Code string `json:"code"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 64*1024)).Decode(&body); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid request body"})
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 45*time.Second)
	defer cancel()

	st, err := s.anthropicOAuth.SubmitCode(ctx, body.Code)
	if err != nil {
		writeJSON(w, http.StatusOK, map[string]any{"ok": false, "error": err.Error(), "status": st})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "status": st, "account": s.anthropicOAuth.Summary()})
}

func (s *Server) handleAnthropicSignInCancel(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "status": s.anthropicOAuth.Cancel()})
}

func (s *Server) handleAnthropicSignOut(w http.ResponseWriter, _ *http.Request) {
	if err := s.anthropicOAuth.SignOut(); err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"ok": false, "error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "status": s.anthropicOAuth.Status()})
}

// handleAnthropicModels returns the models a subscription offers and, when
// asked to add them (or given a provider to refresh), saves them as a
// provider so the router can reach Claude without an API key.
func (s *Server) handleAnthropicModels(w http.ResponseWriter, r *http.Request) {
	var body struct {
		ProviderID string `json:"providerId"`
		Add        *bool  `json:"add"`
	}
	_ = json.NewDecoder(io.LimitReader(r.Body, 16*1024)).Decode(&body)

	if !s.anthropicOAuth.SignedIn() {
		writeJSON(w, http.StatusOK, map[string]any{
			"ok": false, "error": "Anthropic isn't signed in; sign in first",
			"models": auth.AnthropicDefaultModels(),
		})
		return
	}

	baseURL := ""
	cfg := s.store.Get()
	for _, p := range cfg.Providers {
		if (body.ProviderID != "" && p.ID == body.ProviderID) || p.AuthType == auth.AnthropicOAuthAuthType {
			if strings.TrimSpace(p.BaseURL) != "" {
				baseURL = p.BaseURL
				break
			}
		}
	}

	ctx, cancel := context.WithTimeout(r.Context(), 30*time.Second)
	defer cancel()

	models, endpoint, ferr := s.anthropicOAuth.FetchModels(ctx, baseURL)
	warning := ""
	if ferr != nil {
		warning = ferr.Error()
		models = auth.AnthropicDefaultModels()
	}

	shouldAdd := body.Add != nil && *body.Add
	if !shouldAdd && strings.TrimSpace(body.ProviderID) == "" {
		resp := map[string]any{"ok": true, "models": models}
		if endpoint != "" {
			resp["endpoint"] = endpoint
		}
		if warning != "" {
			resp["warning"] = warning
		}
		writeJSON(w, http.StatusOK, resp)
		return
	}

	id := strings.TrimSpace(body.ProviderID)
	if id == "" {
		id = anthropicOAuthProviderID
	}
	provider, err := s.upsertAnthropicOAuthProvider(id, models)
	if err != nil {
		writeJSON(w, http.StatusOK, map[string]any{"ok": false, "error": err.Error(), "models": models})
		return
	}
	resp := map[string]any{"ok": true, "models": models, "provider": provider}
	if endpoint != "" {
		resp["endpoint"] = endpoint
	}
	if warning != "" {
		resp["warning"] = warning
	}
	writeJSON(w, http.StatusOK, resp)
}

// upsertAnthropicOAuthProvider saves (or refreshes) an anthropic-oauth
// provider, keeping the name, headers and any models the user configured.
func (s *Server) upsertAnthropicOAuthProvider(id string, models []auth.AnthropicModelInfo) (config.ProviderConfig, error) {
	cfg := s.store.Get()
	existing := -1
	for i := range cfg.Providers {
		if cfg.Providers[i].ID == id {
			existing = i
			break
		}
	}
	if existing < 0 {
		// Reuse an existing subscription provider so a second Claude provider
		// is not created by signing in again.
		for i := range cfg.Providers {
			if cfg.Providers[i].AuthType == auth.AnthropicOAuthAuthType {
				existing = i
				break
			}
		}
	}

	merged := make([]config.ModelConfig, 0, len(models))
	for _, m := range models {
		thinking := config.ThinkingConfig{}
		if m.Reasoning {
			mode := m.ThinkingMode
			if mode == "" {
				mode = "anthropic-adaptive"
			}
			efforts := m.Efforts
			if len(efforts) == 0 {
				efforts = []string{"low", "medium", "high"}
			}
			def := m.DefaultEffort
			if def == "" {
				def = "medium"
			}
			thinking = config.ThinkingConfig{
				Mode: mode, Efforts: append([]string(nil), efforts...), DefaultLevel: def,
			}
		}
		merged = append(merged, config.ModelConfig{
			ID: m.ID, Alias: config.SanitizeModelAlias(m.ID), Name: m.Name, Enabled: true,
			Inputs: m.Inputs, Reasoning: m.Reasoning,
			Thinking:      thinking,
			ContextWindow: m.ContextWindow, MaxTokens: m.MaxTokens,
			DefaultMaxOut: min(16384, m.MaxTokens), SupportsTools: true,
		})
	}

	if existing >= 0 {
		p := &cfg.Providers[existing]
		p.API = "anthropic-messages"
		p.AuthType = auth.AnthropicOAuthAuthType
		p.APIKey = config.SecretString{}
		p.Enabled = true
		if strings.TrimSpace(p.BaseURL) == "" {
			p.BaseURL = "https://api.anthropic.com"
		}
		p.Models = mergeAnthropicModels(merged, p.Models)
		if err := s.store.Save(cfg); err != nil {
			return config.ProviderConfig{}, err
		}
		return *p, nil
	}

	// A fresh provider must not take an alias another provider already uses.
	mergeAnthropicAliases(cfg.Providers, merged)
	p := config.ProviderConfig{
		ID: id, Name: "Anthropic (Claude Pro/Max)", Enabled: true,
		API: "anthropic-messages", BaseURL: "https://api.anthropic.com",
		AuthType: auth.AnthropicOAuthAuthType, Source: "manual", Models: merged,
	}
	cfg.Providers = append(cfg.Providers, p)
	if err := s.store.Save(cfg); err != nil {
		return config.ProviderConfig{}, err
	}
	return p, nil
}

// mergeAnthropicModels keeps the user's curation (enabled, alias, roles) for
// models already configured, and keeps configured models Anthropic no longer
// lists.
func mergeAnthropicModels(fetched, existing []config.ModelConfig) []config.ModelConfig {
	byID := make(map[string]config.ModelConfig, len(existing))
	for _, m := range existing {
		byID[strings.ToLower(m.ID)] = m
	}
	out := make([]config.ModelConfig, 0, len(fetched)+len(existing))
	seen := make(map[string]bool, len(fetched))
	for _, m := range fetched {
		key := strings.ToLower(m.ID)
		seen[key] = true
		if old, ok := byID[key]; ok {
			m.Enabled = old.Enabled
			m.Name = firstNonEmptyString(old.Name, m.Name)
			if strings.TrimSpace(old.Alias) != "" {
				m.Alias = old.Alias
			}
			if old.Roles != nil {
				m.Roles = old.Roles
			}
			if old.Priority != 0 {
				m.Priority = old.Priority
			}
		}
		out = append(out, m)
	}
	for _, old := range existing {
		if !seen[strings.ToLower(old.ID)] {
			out = append(out, old)
		}
	}
	return out
}

// mergeAnthropicAliases renames a subscription model whose alias another
// provider already owns, so validation accepts the new provider.
func mergeAnthropicAliases(providers []config.ProviderConfig, models []config.ModelConfig) {
	taken := make(map[string]bool)
	for _, p := range providers {
		for _, m := range p.Models {
			alias := strings.TrimSpace(m.Alias)
			if alias == "" {
				alias = config.SanitizeModelAlias(m.ID)
			}
			taken[alias] = true
		}
	}
	for i := range models {
		alias := strings.TrimSpace(models[i].Alias)
		if alias == "" || !taken[alias] {
			continue
		}
		for n := 1; ; n++ {
			candidate := alias + "-sub"
			if n > 1 {
				candidate = alias + "-sub" + strconv.Itoa(n)
			}
			if !taken[candidate] {
				models[i].Alias = candidate
				taken[candidate] = true
				break
			}
		}
	}
}

func firstNonEmptyString(values ...string) string {
	for _, v := range values {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}

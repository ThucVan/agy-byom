package main

// `agy-byom anthropic ...`: sign in with a Claude Pro/Max subscription and turn
// it into a provider, with no API key. The same sign-in the BYOM Studio
// Anthropic card drives over the admin API.

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"agy-byom/internal/antigravity"
	"agy-byom/internal/auth"
	"agy-byom/internal/config"
)

// anthropicOAuthTokenFile is the token the sign-in writes, beside config.json.
const anthropicOAuthTokenFile = "anthropic-oauth.json"

// anthropicProviderID is the provider `--add` creates (or refreshes).
const anthropicProviderID = "anthropic-sub"

func printAnthropicUsage() {
	fmt.Print(`Usage: agy-byom anthropic <subcommand> [flags]

Subcommands:
  login [--method browser|copy_code] [--add] [--sync]
                                            Sign in with a Claude Pro/Max subscription
  status                                    Show the saved Claude subscription
  logout                                    Forget the saved Claude subscription

Options:
  browser      Open a page that comes back to a callback on this machine
  copy_code    Anthropic shows a code; paste it back here (use this on a headless box)

Flags (accepted before or after the subcommand):
  --config path   Path to config.json vault
  --json          Emit machine-readable JSON
  -h, --help      Show this help

Examples:
  agy-byom anthropic login --add --sync     Sign in and route Claude through the subscription
  agy-byom anthropic status --json
`)
}

func cmdAnthropic(args []string) error {
	fs := flag.NewFlagSet("anthropic", flag.ExitOnError)
	cfgPath := fs.String("config", "", "Path to config.json vault")
	methodFlag := fs.String("method", auth.AnthropicLoginBrowser,
		"Login method: browser (local callback) or copy_code (paste the code back)")
	addFlag := fs.Bool("add", false, "Add the Claude models as a provider (anthropic-sub)")
	syncFlag := fs.Bool("sync", false, "Sync Antigravity after adding")
	jsonOut := fs.Bool("json", false, "Emit JSON output")

	flagArgs, positional := splitFlagArgs(fs, args)
	for _, a := range args {
		if a == "--help" || a == "-h" {
			printAnthropicUsage()
			return nil
		}
	}
	if len(positional) == 0 || positional[0] == "help" {
		printAnthropicUsage()
		return nil
	}
	sub := positional[0]
	_ = fs.Parse(append(flagArgs, positional[1:]...))

	store, err := config.NewStore(*cfgPath)
	if err != nil {
		return err
	}
	mgr := auth.NewAnthropicOAuthManager(anthropicTokenPath(store), &http.Client{
		Timeout:   30 * time.Second,
		Transport: config.NewOutboundTransport(func() string { return store.Get().Server.ProxyURL }, 30*time.Second),
	})

	switch sub {
	case "login":
		return anthropicLogin(mgr, store, *methodFlag, *addFlag, *syncFlag, *jsonOut)
	case "status":
		summary := mgr.Summary()
		if *jsonOut {
			b, _ := json.MarshalIndent(summary, "", "  ")
			fmt.Println(string(b))
			return nil
		}
		if !summary.SignedIn {
			fmt.Println("Not signed in to Anthropic. Run `agy-byom anthropic login --add --sync`.")
			return nil
		}
		fmt.Printf("✓ Signed in to Anthropic (expires %s)\n", summary.ExpiresAt.Local().Format(time.RFC3339))
		if summary.Expiring {
			fmt.Println("  the token refreshes on the next request")
		}
		return nil
	case "logout":
		if err := mgr.SignOut(); err != nil {
			return err
		}
		if *jsonOut {
			b, _ := json.MarshalIndent(mgr.Summary(), "", "  ")
			fmt.Println(string(b))
			return nil
		}
		fmt.Println("✓ Signed out of Anthropic; the token file is gone")
		return nil
	default:
		return fmt.Errorf("unknown anthropic subcommand %q", sub)
	}
}

// anthropicTokenPath keeps the token beside the vault, so a custom --config
// keeps its own sign-in.
func anthropicTokenPath(store *config.Store) string {
	return filepath.Join(filepath.Dir(store.Path()), anthropicOAuthTokenFile)
}

// anthropicLogin runs the sign-in and waits for whichever route finishes it:
// the browser's callback on this machine, or a code pasted on stdin.
func anthropicLogin(mgr *auth.AnthropicOAuthManager, store *config.Store, method string, add, sync, jsonOut bool) error {
	st, err := mgr.Start(method)
	if err != nil {
		if jsonOut {
			printAnthropicLoginJSON(false, st, err.Error(), nil)
			return errSilent
		}
		return err
	}

	if !jsonOut {
		fmt.Fprintf(os.Stderr, "Open this URL to sign in with your Claude subscription (%s):\n\n%s\n\n", st.Method, st.URL)
		if st.Manual {
			fmt.Fprintln(os.Stderr, "Then paste the code (or the whole redirect URL) the page shows and press Enter.")
		} else {
			fmt.Fprintln(os.Stderr, "This terminal waits for the browser to come back; you can also paste the code here instead.")
		}
	}

	// A pasted code finishes the sign-in just as the callback would. The
	// goroutine stays parked on stdin if the browser wins; the process exits.
	go func() {
		sc := bufio.NewScanner(os.Stdin)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if line == "" {
				continue
			}
			ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
			_, _ = mgr.SubmitCode(ctx, line)
			cancel()
			return
		}
	}()

	final := waitAnthropicSignIn(mgr, 10*time.Minute)
	if final.State != auth.AnthropicSignInStateDone {
		msg := final.Error
		if msg == "" {
			msg = "the Anthropic sign-in did not finish"
		}
		if jsonOut {
			printAnthropicLoginJSON(false, final, msg, nil)
			return errSilent
		}
		return errors.New(msg)
	}

	summary := mgr.Summary()
	var provider *config.ProviderConfig
	if add {
		fetchCtx, fetchCancel := context.WithTimeout(context.Background(), 30*time.Second)
		p, aerr := addAnthropicProvider(fetchCtx, store, mgr)
		fetchCancel()
		if aerr != nil {
			return aerr
		}
		provider = &p
		if sync {
			if _, serr := antigravity.ApplySync(store.Get()); serr != nil {
				return serr
			}
		}
	}

	if jsonOut {
		printAnthropicLoginJSON(true, final, "", provider)
		return nil
	}
	fmt.Printf("✓ Signed in to Anthropic (expires %s)\n", summary.ExpiresAt.Local().Format(time.RFC3339))
	if provider != nil {
		fmt.Printf("✓ Provider %s saved with %d model(s); restart the gateway or run `agy-byom sync-antigravity`\n",
			provider.ID, len(provider.Models))
	}
	return nil
}

// waitAnthropicSignIn polls until the sign-in reaches a final state.
func waitAnthropicSignIn(mgr *auth.AnthropicOAuthManager, limit time.Duration) auth.AnthropicSignInStatus {
	deadline := time.Now().Add(limit)
	for {
		st := mgr.Status()
		switch st.State {
		case auth.AnthropicSignInStateDone, auth.AnthropicSignInStateFailed, auth.AnthropicSignInStateCanceled:
			return st
		}
		if time.Now().After(deadline) {
			return st
		}
		time.Sleep(250 * time.Millisecond)
	}
}

// anthropicSummaryLine is doctor's one-line verdict on the Claude subscription.
// It never includes the token itself.
func anthropicSummaryLine(s auth.AnthropicTokenSummary) string {
	if !s.SignedIn {
		return "not signed in (run `agy-byom anthropic login`)"
	}
	line := fmt.Sprintf("signed in, expires %s", s.ExpiresAt.Local().Format(time.RFC3339))
	if s.Expiring {
		line += " (refreshes on next request)"
	}
	return line
}

func printAnthropicLoginJSON(ok bool, st auth.AnthropicSignInStatus, errMsg string, provider *config.ProviderConfig) {
	out := map[string]any{"ok": ok, "status": st}
	if errMsg != "" {
		out["error"] = errMsg
	}
	if provider != nil {
		out["provider"] = provider
	}
	b, _ := json.MarshalIndent(out, "", "  ")
	fmt.Println(string(b))
}

// addAnthropicProvider saves (or refreshes) anthropic-sub, fetching live models
// when possible and falling back to the built-in catalog.
func addAnthropicProvider(ctx context.Context, store *config.Store, mgr *auth.AnthropicOAuthManager) (config.ProviderConfig, error) {
	cfg := store.Get()
	idx := -1
	existingBaseURL := ""
	for i := range cfg.Providers {
		if cfg.Providers[i].ID == anthropicProviderID || cfg.Providers[i].AuthType == auth.AnthropicOAuthAuthType {
			idx = i
			existingBaseURL = strings.TrimSpace(cfg.Providers[i].BaseURL)
			break
		}
	}

	rawModels, _, ferr := mgr.FetchModels(ctx, existingBaseURL)
	if ferr != nil || len(rawModels) == 0 {
		rawModels = auth.AnthropicDefaultModels()
	}

	models := make([]config.ModelConfig, 0, len(rawModels))
	for _, m := range rawModels {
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
		models = append(models, config.ModelConfig{
			ID: m.ID, Alias: config.SanitizeModelAlias(m.ID), Name: m.Name, Enabled: true,
			Inputs: m.Inputs, Reasoning: m.Reasoning,
			Thinking:      thinking,
			ContextWindow: m.ContextWindow, MaxTokens: m.MaxTokens,
			DefaultMaxOut: min(16384, m.MaxTokens), SupportsTools: true,
		})
	}

	prov := config.ProviderConfig{
		ID: anthropicProviderID, Name: "Anthropic (Claude Pro/Max)", Enabled: true,
		API: "anthropic-messages", BaseURL: "https://api.anthropic.com",
		AuthType: auth.AnthropicOAuthAuthType, Source: "manual",
	}
	if idx >= 0 {
		existing := cfg.Providers[idx]
		prov.ID = existing.ID
		prov.Name = existing.Name
		prov.CustomHeaders = existing.CustomHeaders
		if strings.TrimSpace(existing.BaseURL) != "" {
			prov.BaseURL = existing.BaseURL
		}
		models = mergeChatGPTModels(models, &existing)
		// An alias another provider already owns must not be taken over.
		dedupeProviderAliases(cfg, prov.ID, "anthropic", models)
		prov.Models = models
		cfg.Providers[idx] = prov
	} else {
		dedupeProviderAliases(cfg, prov.ID, "anthropic", models)
		prov.Models = models
		cfg.Providers = append(cfg.Providers, prov)
	}

	if err := store.Save(cfg); err != nil {
		return config.ProviderConfig{}, err
	}
	notifyGatewayReload(store.Get())
	for _, p := range store.Get().Providers {
		if p.ID == prov.ID {
			return p, nil
		}
	}
	return prov, nil
}

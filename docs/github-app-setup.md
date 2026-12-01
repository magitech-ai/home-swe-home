# GitHub App & Branch Protection Setup (`magitech-factory[bot]`)

## 1. Create the Private GitHub App in `magitech-ai`

1. Go to **GitHub → `magitech-ai` Organization Settings → Developer settings → GitHub Apps → New GitHub App**.
2. Name: `magitech-factory` (or similar unique name).
3. Homepage URL: `https://github.com/magitech-ai/home-swe-home`.
4. **Webhook**: Uncheck *Active* (the daemon is polling-first; no inbound ports required).
5. **Repository permissions** (least privilege — **do NOT grant Administration**):
   - **Contents**: Read and write
   - **Issues**: Read and write
   - **Pull requests**: Read and write
   - **Commit statuses**: Read and write
   - **Checks**: Read-only
   - **Metadata**: Read-only (automatic)
6. **Where can this GitHub App be installed?**: *Only on this account* (`magitech-ai`).
7. Click **Create GitHub App**, note the **App ID**, and click **Generate a private key** (save the `.pem` file to `~/.agents/home-swe-home/magitech-factory.pem` with `chmod 600`).
8. Click **Install App** → select **Only select repositories** → choose `goapauto` and `voice_io`. Note the **Installation ID** from the URL (`.../installations/<INSTALLATION_ID>`).

## 2. Configure Branch Protection / Rulesets on Pilot Repos

On `magitech-ai/goapauto` and `magitech-ai/voice_io` (`main` branch):
- Require a pull request before merging (**0 required human approvals** for lights-out mode).
- Require status checks to pass before merging:
  - Repo CI job (`Test & Lint` on `goapauto`, `source-only` on `voice_io`)
  - `home-swe-home/holdout`
  - `home-swe-home/review`
- Block force pushes and branch deletions.

## 3. Shadow Mode Soak → Live Auto-Merge

1. Copy `factory.example.toml` to `~/.agents/home-swe-home/factory.toml` and fill in `github_app_id`, `github_app_installation_id`, and `github_app_private_key_path`.
2. Verify reviewer calibration: `uv run hsh status`.
3. Run in Shadow Mode (`shadow_mode = true`, `auto_merge_enabled = false`) and inspect `~/.agents/home-swe-home/audit.jsonl` and PR `"SHADOW MODE: WOULD MERGE"` comments.
4. Once satisfied, set `shadow_mode = false` and `auto_merge_enabled = true` per repo.

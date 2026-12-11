# Sicherheit und Grenzen — ai-gateway

**Eine Anwendung mit zwei Fähigkeiten:** Modell-Inferenz **und** OpenCode-Agenten
mit Datei-/Shell-Zugriff (RCE). Das ist bewusst so gewählt (eine App), erhöht
aber den Blast-Radius.

## Credential-Ebenen
```
Client-Token (Scopes) ─► ai-gateway ─► Backend-Token ─► LiteLLM ─► Cloud-Key
                                     └► opencode serve (remote)
```
- **Client-Tokens:** Klartext in `.secrets/clients.yaml` (600, gitignored) für die
  Anzeige im Admin, oder SHA-256-Hash (`token_hash`, dann nicht anzeigbar); im
  Speicher gehasht. Hot-Reload; nie loggen. Optionale `sessions`-Allowlist pro
  Projekt beschränkt Agent-Zugriffe auf bestimmte OpenCode-Sessions.
- **Backend-Token:** pro Backend `token_env` (z. B. `LITELLM_MASTER_KEY`).
- **Cloud-Key:** ausschließlich im **gebündelten LiteLLM** (`.secrets/litellm.env`,
  eigener Prozess `:4001`; später im selben Container). Nicht im Gateway-Code,
  nicht in Client-Tokens, nicht in `gateway.yaml`.

## Risiken
- **RCE:** Agent-Tokens erlauben edit/bash in den freigegebenen Projekten
  (Auto-`always`). Restriktiv ausgeben; Projekt-`deny`-Regeln bleiben wirksam.
- **Ein Prozess:** Inferenz und RCE teilen sich Prozess/Speicher/Rechte. Scopes
  schützen auf API-Ebene, nicht gegen einen Prozess-Kompromiss.
- **Bearer im LAN:** HTTP = Klartext → TLS/Reverse-Proxy empfohlen.
- **Remote-Pfade:** Projektverzeichnisse werden an den OpenCode-Server
  durchgereicht; der Gateway prüft keine lokalen Dateien (Container hat sie nicht).

## Härtung
- Container: **non-root**, read-only Root-FS, nur `data/`/`logs/`/`config/` als
  Volumes; keine unnötigen Capabilities.
- Tokens/Clients: Klartext nur 600/gitignored (Admin-Anzeige bewusst); Hash-only-
  Einträge sind nicht anzeigbar; Rotation via Admin/Datei (Hot-Reload).
- Session-Allowlists: Session-IDs erlauben Zugriff auf den Gesprächsverlauf; nur
  für freigegebene Projekte eintragen, nicht loggen, bei Einschränkung keine neue
  Session erzeugen.
- Netz: nur `:8010` veröffentlichen; LiteLLM/Ollama/OpenCode über LAN-URLs;
  nft-Subnetzregel + TLS davor.
- Audit (`logs/audit.jsonl`) nur Metadaten.

## Rollback
- Container/Dienst stoppen; alte Dienste (Router/Backends) bleiben als Fallback,
  bis `ai-gateway` validiert ist. Keine Datenmigration außer `data/`/`logs/`.

## Docker
- Image privat in GHCR; Pull nur mit GitHub-PAT (`read:packages`).
- Non-root (UID/GID 1000), read-only Root-FS, `tmpfs /tmp`, `cap_drop ALL`,
  `no-new-privileges`.
- Keine Secrets im Image; `.secrets`, `.env`, `data`, `logs` sind ausgeschlossen
  und werden als Volumes gemountet (600/700).
- Write-Token nur auf dem Build-Host; Pull-Rechner erhalten einen Read-Token.
- `bootstrap`-Init läuft kurz als root (Config/Secrets seeden, `chown/chmod`,
  kein Netzwerk); Secrets werden lokal zufällig erzeugt, nie im Image.
  Danach läuft das Gateway non-root mit `cap_drop: ALL`.
- Backup-Export/Import nur mit Admin-Session + `X-Admin-Request`; ZIP enthält optional
  Secrets. Import validiert Manifest/SHA-256/YAML/ENV, schreibt atomar und nutzt nur eine
  transiente `/tmp`-Rollback-Kopie (sofort gelöscht); keine dauerhaften Server-Backups.

## Admin-UI
- Passwortgeschützt (`/admin`), Session-Cookie HttpOnly/SameSite=Strict, serverseitig, TTL.
- Kann `providers.yaml`, `gateway.yaml`, `litellm.env` (Keys), `clients.yaml` ändern und
  Dienste neu starten → **Admin = höchste Rechte**.
- **Kennwort ändern:** Einstellungen → Administrator-Kennwort; verlangt das aktuelle Kennwort,
  schreibt `ADMIN_PASSWORD_HASH` (`gateway.env`) und Klartext `admin-password.txt` (600) und
  invalidiert andere Admin-Sitzungen.
- `litellm.env` (Cloud-Key etc.) ist über die UI sichtbar/editierbar (bewusst).
- Nur im vertrauenswürdigen Netz betreiben; HTTPS/Reverse-Proxy und nft-Subnetz empfohlen.
- systemd erlaubt der App Schreiben in `config/` und `.secrets/` (für die UI).

## Provider-Ansicht
- Die Provider-Einstellungen zeigen **Base-URL** und **Key/Token** direkt (Admin). Keys sind
  damit im Browser sichtbar — nur im vertrauenswürdigen Netz/HTTPS betreiben.

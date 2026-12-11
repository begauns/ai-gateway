# ai-gateway

**Eine Anwendung** für alles: Auth/Scopes, Modell-Proxy (Chat/Vision/Embeddings)
und OpenCode-Agent-Adapter in **einem** Prozess. Später als Docker-Container auf
einem Rechner, während **LiteLLM/Ollama/OpenCode auf anderen Rechnern** laufen.

## Topologie
```
Client ─► ai-gateway (:8010)
            ├─ Auth/Scopes (clients.yaml/tokens.json, Hot-Reload)
            ├─ /v1/models, /v1/chat/completions, /v1/embeddings, /v1/rerank
            ├─ Modell-Routing ─► gebündeltes LiteLLM (:4001, eigener Prozess)
            │                     └─► opencode_go / Ollama (remote)
            └─ Agent-Routing  ─► opencode serve (remote) → Projekt-Agent
```
- Der Gateway hält **keine** Cloud-Keys (die liegen im LiteLLM).
- Projektpfade sind **remote** (Pfad auf dem OpenCode-Host); der Container braucht
  die Projektdateien nicht.

## Konfiguration (persistent)
| Datei | Inhalt |
|---|---|
| `config/gateway.yaml` | `model_backends` (URL, `token_env`, `models`), `agents.servers`/`agents.projects`, `embedding_models`, `rerank_models` |
| `config/providers.yaml` | LiteLLM `model_list` (leer; Beispiele als Kommentar) |
| `.secrets/litellm.env` | Provider-Keys/URLs, `LITELLM_MASTER_KEY` |
| `.secrets/clients.yaml` | **einzige Token-Datei**: pro Client `token`/`token_hash`, `scopes`, `models`, `projects`, `sessions`, `disabled` (Hot-Reload) |
| `.secrets/tokens.json` | optional/legacy (gehasht); falls vorhanden, gemerged |
| `.secrets/gateway.env` | `LITELLM_MASTER_KEY`, Pfade, Limits (600) |
| `data/`, `logs/` | Conversation-Store, Audit (Volumes) |

`gateway.yaml`-Beispiel (leer, wird über die Admin-UI gefüllt):
```yaml
model_backends:
  litellm: { url: "http://127.0.0.1:4001/v1", token_env: LITELLM_MASTER_KEY, models: [] }
agents:
  servers: {}
  projects: {}
embedding_models: []
rerank_models: {}
# Beispiel:
# agents:
#   servers: { main: "http://host.docker.internal:4096" }
#   projects: { example: { server: main, directory: /path/to/project } }
```
Die **Provider** stehen im **gebündelten** LiteLLM
(`config/providers.yaml`, eigener Prozess `:4001`). Der Cloud-Key liegt in
`.secrets/litellm.env`; der Gateway-Prozess sieht ihn nicht.

## Rechte
| Scopes | normales Modell | `oc:*` | Embeddings | Rerank |
|---|---|---|---|---|
| `model` | ✅ | ❌ 403 | ✅ | ✅ |
| `agent` | ❌ 403 | ✅ (Projekt-Allowlist) | ❌ 403 | ❌ 403 |
| beide | ✅ | ✅ | ✅ | ✅ |

`/v1/models` wird pro Token gefiltert; `oc:<projekt>[/<agent>]` bzw.
`oc:<server>@<projekt>`. Zusätzlich kann ein Client pro Projekt auf bestimmte
OpenCode-Sessions eingeschränkt werden (`sessions`); Details siehe Admin-UI.

## Start / Tests (aktuell, Validierung)
```bash
# systemd-User-Units:
systemctl --user enable --now ai-gateway-litellm.service   # LiteLLM :4001
systemctl --user enable --now ai-gateway.service           # App :8010
./scripts/run-tests.sh    # 67 Tests (Mock-Backends)
```

## Docker

**Ein Image, ein Container**: Supervisor startet LiteLLM (`127.0.0.1:4001`) und
das Gateway (`0.0.0.0:8010`). Nach außen nur `:8010`; LiteLLM bleibt intern.

### Dateien

- `Dockerfile`, `.dockerignore`
- `compose.yaml`
- `.env.example`
- `deploy/docker/` (Entrypoint, Supervisor, Wrapper)
- `scripts/publish-image.sh`
- `config/gateway.docker.yaml` (Docker-Variante; OpenCode-Server per LAN)

### Bauen/Pushen (auf docker-host)

```bash
cd <compose-dir>
docker login ghcr.io -u <github-user> --password-stdin < /path/to/write-token
GIT_SHA=<tag> ./scripts/publish-image.sh
```

Das Script baut `linux/amd64` und pusht:

- `ghcr.io/<owner>/ai-gateway:latest`
- `ghcr.io/<owner>/ai-gateway:sha-<tag>`

### Ziehen/Starten (andere Rechner)

```bash
docker login ghcr.io -u <github-user> --password-stdin < /path/to/read-token
docker compose pull
docker compose up -d
```

`compose.yaml` nutzt standardmäßig `ghcr.io/begauns/ai-gateway:${AI_GATEWAY_TAG:-latest}`;
`GHCR_OWNER` kann für Forks überschrieben werden.
Für reproduzierbare Deployments `AI_GATEWAY_TAG=sha-…` setzen.

### Volumes / Secrets

- `./config:/app/config` (`gateway.docker.yaml`, `providers*.yaml`)
- `./.secrets:/app/.secrets` (`gateway.env`, `litellm.env`, `clients.yaml`, 600)
- `./data:/app/data`, `./logs:/app/logs`
- Keine Secrets im Image; `.dockerignore` schließt `.secrets`, `.env`, `data`,
  `logs` aus.
- `LITELLM_MASTER_KEY` muss in `gateway.env` und `litellm.env` identisch sein.
- Admin-Passwortwechsel schreibt `gateway.env`; Provider-Keys werden nach
  `litellm.env` geschrieben; die Wrapper lesen die Dateien bei jedem Start neu.

### Erststart / Rechte

`compose.yaml` enthält einen **`bootstrap`**-Init-Service: er läuft kurz als root,
kopiert fehlende Config-Dateien aus dem Image, erzeugt fehlende Secrets
(`LITELLM_MASTER_KEY`, `ADMIN_SESSION_SECRET`, Admin-Bootstrap-Passwort,
leere `clients.yaml`), setzt `chown/chmod` und beendet sich.
Der Gateway startet erst danach (`depends_on: service_completed_successfully`).

- Vorhandene Dateien werden **nie überschrieben**.
- `ADMIN_PASSWORD` kommt aus `.env` (Default `admin`) und wird nur beim ersten
  Seed in `gateway.env` geschrieben; danach gewinnt ein per UI gesetzter Hash.
- `PUID`/`PGID` in `.env` müssen zum gewünschten Owner passen (Default 1000).

Fallback ohne Init-Service/Compose-V2:

```bash
sudo install -d -o 1000 -g 1000 -m 700 <compose-dir>/data <compose-dir>/logs
sudo chown -R 1000:1000 <compose-dir>/config <compose-dir>/.secrets
sudo chmod 700 <compose-dir>/.secrets <compose-dir>/data <compose-dir>/logs
sudo chmod 600 <compose-dir>/.secrets/*
```

Sonst schlägt der Agent-Test mit `PermissionError` fehl (SessionStore/AuditLogger
können nicht schreiben).

### OpenCode-Hosts

In `config/gateway.docker.yaml`:

```yaml
agents:
  servers:
    main: http://opencode-host:4096
    # weitere Hosts:
    # docker-host: http://host.docker.internal:4096
    # other: http://andere-host:4096
  projects:
    example-project: { server: main, directory: /path/to/project }
```

OpenCode auf dem Docker-Host → `host.docker.internal` (Compose `extra_hosts`);
andere Hosts per LAN-DNS/IP; Container per Service-Name. Weitere Projekte/Hosts
lassen sich über **Einstellungen → Registry** ergänzen.

### OpenMediaVault (Compose-Plugin)

- **Files:** `docker-compose.yml` mit dem Inhalt von `compose.yaml` (enthält
  `init-permissions` und `ai-gateway`).
- **Show environment file:** `.env`, z. B. (`GHCR_OWNER` ist optional, Default `begauns`):

  ```dotenv
  AI_GATEWAY_TAG=latest
  AI_GATEWAY_PUBLISH_PORT=8010
  AI_GATEWAY_PORT=8010
  AI_GATEWAY_HOST=0.0.0.0
  AI_GATEWAY_RESTART_MODE=supervisor
  PUID=1000
  PGID=1000
  TZ=Europe/Berlin
  ```

  Keine App-Secrets hier: `LITELLM_MASTER_KEY`, Provider-Keys und Admin-Hash
  gehören in `.secrets/gateway.env` bzw. `.secrets/litellm.env`.
- **GHCR-Login (privat):** Init und Gateway nutzen dasselbe private Image.
  Einmalig als der Benutzer, der Compose ausführt (meist root):

  ```bash
  sudo install -d -m 700 /root/.config/ghcr
  sudo install -m 600 /dev/null /root/.config/ghcr/read-token
  sudo nano /root/.config/ghcr/read-token   # Read-Token einfügen
  sudo docker login ghcr.io -u <owner> --password-stdin < /root/.config/ghcr/read-token
  ```

  Alternativ interaktiv: `sudo docker login ghcr.io -u <owner>` und Token einfügen.
  Der Read-Token braucht `read:packages`; danach nutzt `docker compose pull` die
  gespeicherten Credentials.
- **Zusätzlich im Compose-Ordner:** Der Bootstrap legt `config/`, `.secrets/`,
  `data/` und `logs/` beim ersten Start automatisch an. File Browser nur für
  spätere Änderungen (z. B. OpenCode-Host) nötig.
- **OpenCode:** in `config/gateway.docker.yaml` `agents.servers.main` passend setzen
  (`http://opencode-host:4096` oder `http://host.docker.internal:4096`).
- **Compose V2:** `init-permissions` nutzt `service_completed_successfully`. Ältere
  Compose-Versionen: manuelles `chown/chmod` gemäß „Erststart / Rechte".
- **Port:** `AI_GATEWAY_PUBLISH_PORT` ist der Host-Port; `AI_GATEWAY_PORT` bleibt
  der Container-Port (8010).

### Neustarts

- `AI_GATEWAY_RESTART_MODE=supervisor` in `.env`
- Admin-Buttons nutzen `supervisorctl`; App-/All-Neustarts laufen über einen
  detached Stop/Start-Helper (sonst stirbt `supervisorctl` mit dem Gateway).
- Bei App-/All-Neustart ist die Admin-Session weg (erneut anmelden); die UI pollt
  `/health` und lädt automatisch neu.
- Systemd wird auf docker-host nicht mehr verwendet; alte Units auf dem bisherigen
  Host sind gestoppt/deaktiviert. Rollback: Units wieder enablen/starten.

## Admin-UI (Browser)

- **Übersicht:** oben Gateway-Name, **Base-URL**, Admin-UI, Health und Auth-Header; darunter
  **Endpunkte**, **Backends** (LiteLLM), **Agent-Server**, Status-Zähler sowie Provider/Agenten/
  Reranker/Pfade.
- **Modelle-Tab:** zeigt je Modell den **Provider** (aus den Provider-Einstellungen abgeleitet)
  sowie den Typ (chat/embedding/agent/rerank).
- **Modell/Agent testen:** Typ-Erkennung — `chat` → Prompt „Antworte exakt mit: PONG";
  `embedding` → `/v1/embeddings` (Dimension + Beispielwerte); `agent` → echter Agent-Test
  (Tools, mit Bestätigung); `rerank` → erste Zeile = Query, weitere Zeilen = Dokumente,
  Ausgabe als Ranking mit Score und Dokumenttext.
- **Fähigkeiten:** Button neben „Testen" — fragt LiteLLM `/model/info` (Provider, Max-Tokens,
  Vision/Tools/Reasoning/Streaming, Preise); bei OpenRouter zusätzlich `/models`
  (Kontextlänge, Modalitäten, Free-Status), bei Ollama `/api/show` (Kontextfenster, Parameter,
  Quantisierung, Capabilities), bei TEI `/info` (Reranker) bzw. Agent-Projekt/Server.
- **Datenquelle Übersicht/Modelle:** die Konfiguration unter Provider
  (`providers.settings.yaml`, `providers.yaml`) und `gateway.yaml` `agents.projects` —
  nicht die Live-LiteLLM-Liste. Änderungen wirken zur Laufzeit nach Neustart der Dienste;
  der Modell-Test lädt die aktuelle `gateway.yaml`.

- URL: `http://<host>:8010/admin` — **Passwort-Login**.
- Passwort: liegt in `.secrets/admin-password.txt` (600); der Hash steht in
  `.secrets/gateway.env` (`ADMIN_PASSWORD_HASH`), Session-Secret `ADMIN_SESSION_SECRET`.
- Tabs: **Übersicht**, **Modelle** (inkl. Test), **Provider** (Formular), **Clients / Tokens**,
  **Einstellungen**. Unter **Einstellungen → Erweitert (nur Ausnahmen)** liegen die Roh-Editoren
  für **gateway.yaml**, **providers.yaml**, **litellm.env** und **clients.yaml**; normalerweise
  nicht nötig: Keys/Base-URLs kommen aus dem Provider-Formular, Modelle/Agenten/Reranker aus
  der Übernahme, Clients aus der Clients-Tabelle.
- **Provider-Formular:** Tabelle mit Model-Name, Provider/Modell (z. B. `openai/gpt-4o`),
  Key-ENV, Base-ENV, Modus (embedding); Zeilen hinzufügen/löschen. Key-/Base-ENV-Vorschläge
  aus `litellm.env`; „Erweitert" erlaubt YAML direkt.
- **Provider-zuerst:** Provider-Einstellungen (Name, Prefix, Discovery, Base-URL, Key/Token)
  → „Modelle abrufen" fragt die verfügbaren Modelle beim Provider ab (Discovery `openai`
  OpenAI-kompatibel, `anthropic`, `gemini`, `tei`, `none` = manuell) → Checkbox-Auswahl →
  „Auswahl übernehmen" schreibt `providers.yaml` **und** `gateway.yaml`, danach „LiteLLM + App
  neu starten".
- **Provider-Tabelle:** Name | Prefix | Discovery | **Base-URL (Override)** | **Provider Key/Token**.
  Key/Token und Base-URL werden direkt angezeigt (Admin) und sind überschreibbar.
- **+ Provider:** Auswahl aus LiteLLM-Presets (OpenAI, Anthropic, Gemini, OpenRouter,
  opencode_go, Ollama, Mistral, Groq, DeepSeek, xAI, Azure, TEI) sowie **TEI Rerank** — Prefix, Discovery und
  Base-URL werden **vorausgefüllt**; zusätzlich **„Manuell"** für LiteLLM-fremde Provider.
- **Modell-/Agenten-Discovery:** „Verfügbare Modelle/Agenten abrufen" — Chat-Provider liefern
  Modelle; der Agent-Provider (`opencode-agent`) liefert **alle OpenCode-Projekte** (`/project`-
  Worktrees + Session-Verzeichnisse unter den `AGENT_PROJECT_ROOTS`, ohne `/tmp`) und die OpenCode-Agenten zur
  Auswahl. Ausgewählte Projekte werden nach `gateway.yaml` (`agents.projects`) übernommen; danach
  App neu starten.
- **Konfigurierte Modelle/Agenten:** eine gemeinsame Liste — Modelle (Name, Provider/Modell,
  **Modus-Override** `chat`/`embedding`), Agenten (Projekt, `Server:Verzeichnis`, Modus `agent`
  fest) und **Reranker** (Name, Base-URL, Modus `rerank` fest). Modell-Speichern synchronisiert
  `gateway.yaml` (Modelle + `embedding_models` + `rerank_models`); Agenten werden über die
  Discovery („Modelle/Agenten abrufen") ausgewählt und in `gateway.yaml` `agents.projects`
  übernommen; per × entfernbar. Danach App neu starten.
- **Embedding-Erkennung automatisch:** TEI = alle Embeddings; sonst Namensmuster
  (`embed`, `bge`, `nomic`, `mxbai`, `gte`, `e5`, …). Provider mit Modus `rerank` werden
  nicht als Embeddings übernommen, sondern in `gateway.yaml` `rerank_models` geschrieben.
- **Write-Through:** Key/Token → `<NAME>_API_KEY`, Base-URL → `<NAME>_BASE_URL` in
  `.secrets/litellm.env`; danach LiteLLM neu starten. Der Key selbst wird **nicht** in der
  Provider-Config gespeichert.
- **apply_base (intern):** Base-URL wird nur bei Ollama/TEI/eigenen Servern als `api_base`
  in die LiteLLM-Modelle geschrieben; Cloud-Provider nutzen ihre Defaults.
- **TEI (Text Embeddings Inference):** Discovery `tei` liest `/info`; Übernahme erzeugt
  `openai/<model_id>` mit `api_base: <tei>/v1` und `mode: embedding` (TEI muss
  OpenAI-kompatible `/v1/embeddings` anbieten).
- **TEI Rerank:** Provider-Modus `rerank` (Preset „TEI Rerank", Discovery `tei`, Base z. B.
  `http://localhost:8082`). Übernahme schreibt `gateway.yaml` `rerank_models`
  (kein LiteLLM-Eintrag). Aufruf: `POST /v1/rerank` mit
  `{"model":"BAAI/bge-reranker-v2-m3","query":"…","documents":["…"],"top_n":5}`
  (alternativ `texts` bzw. `[{"text":"…"}]`); Antwort
  `{"results":[{"index":0,"relevance_score":0.999}]}`. Benötigt `model`-Scope.
- **Clients / Tokens:** oben eine Namensübersicht aller Clients, darunter die Tabelle.
- **Backup & Wiederherstellung:** unter **Einstellungen** als ZIP herunterladen/hochladen.
  Standardmäßig inkl. Secrets (Checkbox); Import validiert Manifest/Hashes/YAML/ENV,
  schreibt atomar, hält nur eine transiente `/tmp`-Rollback-Kopie (sofort gelöscht) und
  startet App + LiteLLM neu. Kein dauerhaftes Server-Backup; danach erneut anmelden.
- **Administrator-Kennwort ändern:** unter **Einstellungen** mit aktuellem/neuem Kennwort;
  schreibt `ADMIN_PASSWORD_HASH` in `gateway.env` und das Kennwort in
  `.secrets/admin-password.txt` (600), meldet andere Admin-Sitzungen ab — ohne Neustart.
- **Client anlegen** zeigt **Basis-URL + Token + Header**; der Token wird in
  `.secrets/clients.yaml` (600) hinterlegt, damit er unter „Bearbeiten" sichtbar ist.
  `token_hash` wird weiterhin unterstützt — solche Alt-Einträge sind nicht anzeigbar.
- **Client bearbeiten:** Zeile → **„Bearbeiten"** — Name (umbenennen), Scopes, Modelle, Projekte,
  `disabled`; der **hinterlegte Token wird angezeigt**, ist editierbar und kopierbar.
  **„Token neu erzeugen"** ersetzt ihn an derselben Stelle (bisheriger Token sofort ungültig).
  Unter **„Verfügbare Modelle/Projekte anzeigen"** lassen sich die bekannten Modelle und
  Projekte als Chips einblenden (Klick = auswählen/abwählen, `*` = alle) und befüllen die
  Komma-Felder. Änderungen greifen per Hot-Reload ohne Neustart.
- **Session-Einschränkung (optional):** pro Client und Projekt eine Allowlist von
  OpenCode-Session-IDs. „Sessions laden" fragt `GET /admin/api/projects/<projekt>/sessions`
  ab; Auswahl per Chip, keine Auswahl = alle Sessions. Bei genau einer erlaubten Session wird
  sie automatisch genutzt, bei mehreren muss der Client `X-OpenCode-Session: ses_…` senden.
  Nicht erlaubt → 403, unbekannt → 404; bei Einschränkung wird **keine neue Session** erzeugt.
- **Zugangsdaten:** pro Client ein kopierfertiger Setup-Block — Base-URL, Token, Auth-Header,
  Scopes, Modelle, Projekte, **verfügbare Modelle** (Chat/Embeddings/Rerank/Agenten, gefiltert
  nach Scopes/Allowlist), Session-Einschränkung, Endpunkte und passendes curl-Beispiel;
  „Alles kopieren" und Token-Rotation direkt im Block.
- Editoren validieren vor dem Schreiben (YAML/Registry/ENV), legen `.bak` an;
  **Neustart-Buttons** für LiteLLM/App (mit Bestätigung im UI).

## Grenzen
- Ein Prozess = **Inferenz + RCE** (gemeinsamer Blast-Radius). Scopes/Projekt-
  Allowlist mildern das auf API-Ebene, nicht auf OS-Ebene.
- Statische Registry (keine Auto-Discovery); `gateway.yaml`-Änderungen brauchen
  einen Neustart. Tokens/Clients sind Hot-Reload.
- Keine TLS-Terminierung (Reverse-Proxy davor).

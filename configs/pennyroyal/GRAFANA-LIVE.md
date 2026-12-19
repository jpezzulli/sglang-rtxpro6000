# Grafana Live (optional)

Penny Royal can push a short-term view of a running server to Grafana Live. It
is off until you turn it on, and nothing about inference depends on Grafana
being reachable: if the connection drops, the server keeps serving and the
display comes back when the connection does. The normal Prometheus `/metrics`
endpoint is unchanged and stays the record of history; Live is only what someone
watching right now sees.

## Turn it on

Two settings, both in your Pennyroyal settings file (see
`configs/pennyroyal/pennyroyal.env.example`), both absent by default:

```
PENNY_GRAFANA_LIVE_URL=wss://grafana.example.org/api/live/push/pennyroyal
PENNY_GRAFANA_LIVE_TOKEN_FILE=/etc/pennyroyal/grafana-live.token
```

- `PENNY_GRAFANA_LIVE_URL` — `ws://` or `wss://`, a host or bracketed IPv6, an
  optional numeric port, an optional proxy path in front of the fixed route, and
  a stream id of letters, digits, `-` and `_`. Nothing else: no user name,
  password, query, fragment or space, so no way to smuggle a credential in.
  Give each service its own stream id; two servers on one Grafana otherwise
  write over each other's frames.
- `PENNY_GRAFANA_LIVE_TOKEN_FILE` — the path of the file holding the token, not
  the token. The server reads that file; the configurator and the generated
  launch files carry its path and nothing else. Keep the secret out of `.env`,
  off the command line, and out of anything you paste into an issue.

`./configure-penny` asks for both in the advanced section, and asks for the token
path only once you have given a destination. A blank destination is off; answer
`none` there to clear a saved pair, which blanks both lines so nothing you export
can bring it back. A destination with no token file is refused rather than saved.

## Ask Grafana for a credential

Issue a **dedicated** service-account token and authorise it to publish Live
data. Do not reuse an admin or viewer credential: that token is what anyone who
can reach your Grafana can write your streams with.

Against one isolated Grafana 10.2.6, a WebSocket push returned **403 with a
Viewer token and with an Editor token, and went through with an Admin** token.
That is one version on one setup, measured once — not a claim about Grafana
permissions. Start with the narrowest token authorised to publish and see what
arrives.

## Import the dashboard

Import `configs/pennyroyal/grafana-live.json`, the dashboard beside this guide.
It reads the built-in Grafana Live Measurements data source on the channel
`stream/${stream}/inference`, with a `stream` text box defaulting to
`pennyroyal`, so it follows the stream id you configured. Its panels carry the
ten aggregate numbers, refreshed once a second: no prompts, no request content,
nothing that identifies a customer.

## `wss://` in production

Use `wss://` with a valid TLS certificate for anything that leaves the machine;
plain `ws://` is for a local, trusted Grafana. Behind a reverse proxy, the proxy
path goes in front of the route:
`wss://grafana.example.org/grafana/api/live/push/pennyroyal`.

## Containers

For a container the token path is a path **inside** the container, and you mount
it yourself: no mount, service or port is added for it.

Point `PENNYROYAL_IMAGE` at a Live-capable 3.3 image first — the shipped default
in `docker/pennyroyal/compose.yaml` is an older tag, and an image without the
publisher simply publishes nothing. Then a compose override beside it is enough:

```yaml
# docker/pennyroyal/compose.override.yaml
services:
  pennyroyal:
    volumes:
      - type: bind
        source: /etc/pennyroyal/grafana-live.token   # on the host
        target: /run/secrets/grafana-live.token      # in the container
        read_only: true
        bind:
          create_host_path: false
```

with the two settings naming the container path in `.env`, and
`docker compose -f docker/pennyroyal/compose.yaml -f \
docker/pennyroyal/compose.override.yaml up`.

A generated launch folder does not read that override. Its `run.sh` carries the
two `-e` pairs when the pair was configured at the save, and the bind goes with
them — one `--volume` line of its own, added the same way the mounts above are,
before the `exec docker` at the end:

```bash
docker_args+=(--volume "/etc/pennyroyal/grafana-live.token:/run/secrets/grafana-live.token:ro")
```

A folder generated with Live off forwards neither name and stays off however the
shell looks today: `--check` reads the folder's own `-e` lines, so it reports
what that folder will start rather than what is exported now.
A hand-written `docker run` needs the same: two `-e` pairs and one read-only
mount.

## Needs a 3.3 frontend

The publisher is part of the 3.3 Rust frontend and is only reached when the
server runs with `--enable-metrics`, which the maintained recipes and the
generated startup files already pass. Without it — or on an older image or
checkout — the server launches normally and publishes nothing.

# Chicken sounds monitoring: working notes for Claude

A fixed microphone in a poultry barn. The first question is whether it can tell observed pecking and feeding apart from feeder motors and fans across days. `monitor.py` extracts per-clip features (energy, zero crossings, clipping); `evaluate.py` scores labelled sessions with whole-session hold-out.

Live page: https://oasisagritech.org/products/chicken/ ("Poultry sound monitor"). The page's browser analyser ports `monitor.py` and must give the same numbers.

Read `README.md` first.

## Owner and priorities (all Oasis Agritech projects)

- Owner: Hicham Haddad (GitHub `oasisagritech`). He is not a programmer: explain in plain
  words and lead with what it means on the farm.
- Projects are for Egyptian farms, built cheap and simple first, offline, with no paid cloud services.
  Each product has a live page and build kit on https://oasisagritech.org.
- Ask before anything public or outward: merging or pushing to `main`, deploying the website,
  buying anything.
- Commit email: `227237375+oasisagritech@users.noreply.github.com`. Never commit the personal email.

## Where things live

| What | Where |
|---|---|
| This repo on this PC | `C:\Users\hadda\code\oasis-chicken-sounds-monitoring` |
| Live website source (deployed) | `C:\Users\hadda\code\oasisagritech-site`, Cloudflare Worker `oasis-agritech-project-catalog`, `npm run deploy` |
| Website pull request #2 (older copy of the site) | `oasisagritech/oasisagritech-website`. It predates Drumline and PivotEye: merging and deploying it as-is would remove them from the live site |
| Other products | oasis-chicken-sounds-monitoring, oasis-fish-monitoring, ptadsp-observation-tools, oasis-drumline, oasis-hatch-listener, oasis-pivoteye (local folder `pivoteye`), all under `C:\Users\hadda\code\` |

Cloud "project threads" on claude.ai also work on these repos and open pull requests from
`claude/project-thread-*` branches. Check open PRs before changing the same files.

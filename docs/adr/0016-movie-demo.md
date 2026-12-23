# 0016: Movie search demo

Date: 2026-12-23. Status: accepted.

## Context
Readers should see Nearpoint work without installing it: type "a movie
about a lonely robot", get the closest films and the search time. The API
has no authentication (docs/api.md), so it can't face the internet. The
data is the CMU Movie Summary Corpus (42,306 plots, CC BY-SA).

## Decision
- **Its own binary, no proxy.** `demo` (in `crates/server`) opens the data
  directory in-process and serves the page, `/health` and `POST /search`,
  which takes a vector and nothing else. Results, `ef` and body size
  (16 KiB) are constants. The database API isn't running, so there is no
  route to forget to block.
- **The visitor's browser embeds the query** with the model and revision
  that embedded the corpus. No API key, no cost per search, and the text
  itself is never sent.
- **One vector per ~60-word passage**, not per plot, and a film ranks by
  its best passage. The passage that matched is what the page shows.
- **Model: gte-small** (384-d, 8-bit, 34 MB). Table below.
- **IVF-PQ without exact vectors** (`demo/collection.json`), though
  280,325 passages would fit HNSW: half the memory (409 against 843 MB
  phys_footprint on the Mac) for the same results, and 205 MB on disk.
- **The data is baked into the image** (`Dockerfile.vercel`), downloaded
  from the GitHub release `movies-1` and checked against its SHA-256. There
  is nothing to back up, and an instance can stop when idle.
- **Hosted on Vercel's free plan** as a container, deployed from CI after
  the tests pass. The CI secret is a deploy hook: it can only start a build
  of `main`, unlike an account token.

## How the model was picked
38 plain descriptions of well-known films, searched among those films and
1,100 to 1,200 others; how many had the right film first, and in the first
12 (what the page shows). All 8-bit, title prepended.

| Model | Text per vector | First | In first 12 | MRR |
|-------|-----------------|------:|------------:|----:|
| multi-qa-MiniLM-L6-cos-v1 | whole plot (512 tokens) | 21 | 31 | 0.659 |
| gte-small | whole plot (512 tokens) | 18 | 33 | 0.639 |
| all-MiniLM-L6-v2 | 60 words | 25 | 37 | 0.747 |
| multi-qa-MiniLM-L6-cos-v1 | 60 words | 21 | 36 | 0.684 |
| gte-small | 120 words | 23 | 35 | 0.731 |
| **gte-small** | **60 words** | **27** | **38** | **0.806** |

With whole plots, "a movie about a lonely robot" had WALL-E 50th at best:
one vector for a long plot averages everything that happens in it. 38
queries rank the models only roughly; the gap between whole plots and
passages is the solid part.

**On the full corpus it is much harder.** With all 280,325 passages, the
expected film is first for 13 of the 38 queries and in the first 12 for
25. Exact search gives 13 and 24, so the index loses nothing: many of the
42,000 films fit a one-line description, and "a lonely robot" brings up
Robot Stories and Automatons, not WALL-E. Counting a film's second and
third best passages changed nothing measurable. The other models were not
run on the full corpus.

## Alternatives
- **Caddy in front of the server:** it can restrict paths and body size,
  but not `k` and `ef` inside the JSON, and it is a second process.
- **Embedding on the server:** no 34 MB download for the visitor, but it
  needs an ONNX runtime dependency, more RAM, and the visitor's text.
- **A volume for the data:** needed only if the data changed.
- **Fly.io:** worked out first, but it needs a payment method. Cloudflare's
  free plan is too small (128 MB of memory); its containers are paid.

## Consequences and limits
- The image is linux/amd64, 171 MB. In a container limited to 1 CPU and
  1 GB (emulated amd64 on the Mac mini) it was up in 1.8 s, peaked at
  ~500 MB RSS and spent 1.7 ms per search (p50). These are sizing
  numbers, not benchmarks; the page says so and links to RESULTS.md.
- The first visit downloads the model (34 MB) from Hugging Face and the
  library from jsDelivr, both pinned. If either is down, the page says the
  model could not be loaded.
- No per-visitor rate limit: a search costs a few milliseconds, and the
  free plan stops the demo rather than billing for overuse. Add one if
  someone abuses it.

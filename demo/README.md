# Movie search demo

Live at <https://nearpoint-demo.vercel.app>.

Describe a movie in your own words; the page shows the films whose plots
are closest in meaning. Design and reasons: `docs/adr/0016-movie-demo.md`.

- `embed.mjs`: corpus → vectors, once, offline.
- `crates/server/src/bin/demo.rs`: serves the page and one search route.
- `index.html`: embeds the visitor's text in the browser, then searches.

## Build the data

Needs Node 20+ and about 1.5 GB under `~/data/Nearpoint/movies`. The
download is 48 MB, from a slow server.

```sh
M=~/data/Nearpoint/movies
mkdir -p $M/corpus
curl -fL http://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz |
    tar -xz -C $M/corpus --strip-components 1

(cd demo && npm ci && node embed.mjs $M/corpus $M/bulk)   # about ten minutes

cargo run --release -p server -- --data-dir $M/db & SERVER=$!
until curl -sf http://127.0.0.1:7700/health; do sleep 0.2; done
B=http://127.0.0.1:7700/collections/movies
curl -fXPUT $B -H 'content-type: application/json' -d @demo/collection.json
for f in $M/bulk/*.bulk; do
    curl -fXPOST $B/points/bulk -H 'content-type: application/octet-stream' --data-binary @$f
done
curl -fXPOST $B/seal
until curl -s $B | grep -q ivf_pq; do sleep 2; done   # compressed in the background, about a minute
kill $SERVER
```

## Run it

```sh
cargo run --release -p server --bin demo -- --data-dir ~/data/Nearpoint/movies/db
# http://127.0.0.1:7800
```

Or as the image that gets deployed, which downloads the prepared data from
the [movies-1 release](https://github.com/devang47/Nearpoint-DB/releases/tag/movies-1):

```sh
docker build -f Dockerfile.vercel -t nearpoint-demo .
docker run --rm -p 127.0.0.1:7800:80 nearpoint-demo
```

## Deploy (Vercel)

Every push to `main` deploys once the tests pass: the `deploy` job in
`.github/workflows/ci.yml` calls a Vercel deploy hook, and Vercel builds
`Dockerfile.vercel`. `vercel.json` turns off Vercel's own deploy on every
push, which wouldn't wait for the tests.

Set up once, in the Vercel project: framework preset "Container", the
GitHub repo connected, and a deploy hook for `main` whose URL is the
repository secret `VERCEL_DEPLOY_HOOK`.

If the data changes, publish it as a new release (`movies-2`) and update
the URL and checksum in `Dockerfile.vercel`:

```sh
tar -C ~/data/Nearpoint/movies/db --exclude LOCK -czf movies-db.tar.gz collections
```

## Data licence

[CMU Movie Summary Corpus](https://www.cs.cmu.edu/~ark/personas/), David
Bamman, Brendan O'Connor and Noah Smith, "Learning Latent Personas of Film
Characters", ACL 2013. CC BY-SA; the plots are from Wikipedia. The page
credits both. The model is
[gte-small](https://huggingface.co/Xenova/gte-small) (MIT).

//! The public movie search demo (demo/README.md, ADR 0016). Opens a data
//! directory in-process and serves one page and one search route, so none
//! of the unauthenticated API in docs/api.md is reachable from outside.

use std::collections::HashSet;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Context;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::Html;
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Parser;
use engine::Db;
use engine::collection::{Collection, SearchOptions};
use serde::Deserialize;
use serde_json::{Value, json};
use storage::wal::SyncPolicy;
use tokio::signal::unix::{SignalKind, signal};

#[cfg(test)]
#[path = "common/http.rs"]
mod http;

/// Films shown, and the passages searched to find them: a film has several
/// passages (demo/embed.mjs), and shows up once. Fixed, so a visitor can't
/// raise the cost of a search.
const FILMS: usize = 12;
const PASSAGES: usize = 60;
const EF: usize = 128;
/// A 384-d vector is ~8 KiB of JSON.
const MAX_BODY: usize = 16 << 10;

#[derive(Parser)]
#[command(about = "Nearpoint movie search demo")]
struct Args {
    /// Data directory holding a `movies` collection (demo/README.md).
    #[arg(long, env = "NEARPOINT_DATA_DIR")]
    data_dir: PathBuf,
    #[arg(long, env = "NEARPOINT_BIND", default_value = "127.0.0.1:7800")]
    bind: SocketAddr,
}

fn router(movies: Arc<Collection>) -> Router {
    Router::new()
        .route(
            "/",
            get(|| async { Html(include_str!("../../../../demo/index.html")) }),
        )
        .route("/health", get(|| async { "ok" }))
        .route("/search", post(search))
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .with_state(movies)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    vector: Vec<f32>,
}

/// The films with the nearest passages, and the time spent in the engine only.
async fn search(
    State(movies): State<Arc<Collection>>,
    Json(q): Json<Query>,
) -> Result<Json<Value>, (StatusCode, String)> {
    tokio::task::spawn_blocking(move || {
        let opts = SearchOptions {
            ef: Some(EF),
            with_payload: true,
            ..SearchOptions::default()
        };
        let start = Instant::now();
        let hits = movies
            .search(&q.vector, PASSAGES, &opts)
            .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let mut seen = HashSet::new();
        let hits: Vec<Value> = hits
            .into_iter()
            .map(|h| (h.id / 1000, h.payload)) // ids: demo/embed.mjs
            .filter(|(film, _)| seen.insert(*film))
            .take(FILMS)
            .map(|(film, p)| json!({"wikipedia_id": film, "movie": p}))
            .collect();
        Ok(Json(
            json!({"hits": hits, "search_ms": ms, "passages": movies.len()}),
        ))
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt().init();
    let args = Args::parse();
    let db = Db::open(&args.data_dir, SyncPolicy::Batch)
        .with_context(|| format!("opening {}", args.data_dir.display()))?;
    let movies = db
        .get("movies")
        .context("no `movies` collection in the data directory")?;
    let listener = tokio::net::TcpListener::bind(args.bind)
        .await
        .with_context(|| format!("binding {}", args.bind))?;
    tracing::info!(passages = movies.len(), "listening on http://{}", args.bind);
    let mut term = signal(SignalKind::terminate())?;
    axum::serve(listener, router(movies))
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
        })
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the page, the health check and a bounded search answer; the
    /// database API doesn't.
    #[tokio::test]
    async fn exposes_only_a_bounded_search() {
        let dir = std::env::temp_dir().join(format!("np-demo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let db = Db::open(&dir, SyncPolicy::Batch).unwrap();
        let cfg = serde_json::from_value(json!({"dim": 2, "metric": "cosine"})).unwrap();
        let movies = db.create("movies", cfg).unwrap();
        // 25 films with two passages each.
        let ids: Vec<u64> = (0..50).map(|i| i / 2 * 1000 + i % 2).collect();
        let vectors: Vec<f32> = (0..50).flat_map(|i| [1.0, i as f32]).collect();
        let payloads: Vec<Value> = ids
            .iter()
            .map(|i| json!({"title": format!("m{}", i / 1000)}))
            .collect();
        movies.upsert_batch(&ids, &vectors, &payloads).unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(axum::serve(listener, router(Arc::clone(&movies))).into_future());
        tokio::task::spawn_blocking(move || {
            let call = |method: &str, path: &str, body: &str| {
                let mut c = http::Http::new(&addr);
                c.call(method, path, "application/json", body.as_bytes())
                    .unwrap()
            };
            assert_eq!(call("GET", "/", "").0, 200);
            assert_eq!(call("GET", "/health", "").0, 200);

            let query = json!({"vector": [1, 0]});
            let reply = http::Http::new(&addr)
                .json("POST", "/search", &query)
                .unwrap();
            let hits = reply["hits"].as_array().unwrap();
            assert_eq!(hits.len(), FILMS);
            for (i, h) in hits.iter().enumerate() {
                assert_eq!(h["wikipedia_id"], i, "each film once, nearest first");
                assert_eq!(h["movie"]["title"], format!("m{i}"));
            }

            for bad in [
                r#"{"vector": [1]}"#,
                r#"{"vector": [0, 0]}"#,
                r#"{"vector": [1, 0], "k": 10000}"#,
                r#"{"vector": [1, 0], "ef": 10000}"#,
                "{",
            ] {
                let status = call("POST", "/search", bad).0;
                assert!((400..500).contains(&status), "{bad}: {status}");
            }
            let big = format!(r#"{{"vector": [1{}]}}"#, ",1".repeat(MAX_BODY / 2));
            assert_eq!(call("POST", "/search", &big).0, 413);

            for (method, path) in [
                ("DELETE", "/collections/movies"),
                ("PUT", "/collections/x"),
                ("GET", "/collections"),
                ("GET", "/metrics"),
                ("POST", "/collections/movies/points"),
                ("POST", "/collections/movies/points/delete"),
                ("POST", "/collections/movies/attach_billion"),
            ] {
                assert_eq!(call(method, path, "{}").0, 404, "{method} {path}");
            }
        })
        .await
        .unwrap();
        assert_eq!(movies.len(), 50);
        drop((movies, db));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

// Turns the CMU Movie Summary Corpus into bulk upsert bodies (docs/api.md),
// <out dir>/<n>.bulk, one per process.
//   node embed.mjs <MovieSummaries dir> <out dir> [processes, default 8]
// Takes about ten minutes. See README.md for the whole sequence.
import { fork } from "node:child_process";
import { appendFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { pipeline } from "@huggingface/transformers";

// Must match index.html: vectors from another model or revision aren't comparable.
const MODEL = "Xenova/gte-small";
const REVISION = "5927d1727bb12db490052a1b33265ad78058de08";
const DIM = 384;
// One vector per whole plot buries what a visitor remembers in everything
// else that happens, so each passage of about this many words gets its own.
const WORDS = 60;

const [dir, out, processes = "8", shard] = process.argv.slice(2);
if (!out) throw new Error("usage: node embed.mjs <MovieSummaries dir> <out dir> [processes]");

/** Whole sentences packed into passages of at most WORDS words (a longer
 *  sentence is its own passage). */
function passages(plot) {
  const done = [];
  let sentences = [], words = 0;
  for (const s of plot.split(/(?<=[.!?])\s+/)) {
    const n = s.split(/\s+/).length;
    if (words && words + n > WORDS) {
      done.push(sentences.join(" "));
      sentences = [];
      words = 0;
    }
    sentences.push(s);
    words += n;
  }
  return [...done, sentences.join(" ")];
}

/** [{ id, title, genres, year?, passage }], in corpus order. */
function points(mine) {
  const lines = (f) => readFileSync(`${dir}/${f}`, "utf8").split("\n").filter(Boolean).map((l) => l.split("\t"));
  const meta = new Map(lines("movie.metadata.tsv").map((c) => [c[0], c]));
  return lines("plot_summaries.txt").filter((_, i) => mine(i)).flatMap(([id, plot]) => {
    const m = meta.get(id);
    if (!m) return []; // ~100 plots have no metadata, so no title
    const text = plot
      .replaceAll("{{'}}", "'")
      .replace(/\{\{.*?\}\}|<[^>]*>/g, " ") // leftover wiki markup
      .replace(/\s+/g, " ")
      .trim();
    if (!text) return [];
    const year = Number(m[3].slice(0, 4));
    const movie = { title: m[2], genres: Object.values(JSON.parse(m[8])), ...(year && { year }) };
    // demo.rs gets the film (its Wikipedia page id) back as id / 1000.
    return passages(text).map((passage, i) => {
      if (i >= 1000) throw new Error(`film ${id} has over 1000 passages`);
      return { id: Number(id) * 1000 + i, ...movie, passage };
    });
  });
}

function block(batch, vectors) {
  const payload = Buffer.from(batch.map(({ id, ...p }) => JSON.stringify(p)).join("\n"));
  return Buffer.concat([
    Buffer.from(Uint32Array.of(batch.length, DIM, payload.length).buffer),
    Buffer.from(BigUint64Array.from(batch, (p) => BigInt(p.id)).buffer),
    Buffer.from(vectors.buffer),
    payload,
  ]);
}

const load = () => pipeline("feature-extraction", MODEL, {
  dtype: "q8", revision: REVISION, session_options: { intraOpNumThreads: 1 },
});

if (shard === undefined) {
  mkdirSync(out, { recursive: true });
  await (await load()).dispose(); // cached here, so the processes don't each download it
  for (let i = 0; i < Number(processes); i++) {
    fork(import.meta.filename, [dir, out, processes, String(i)]).on("exit", (code) => {
      if (code !== 0) process.exitCode = 1;
    });
  }
} else {
  const embed = await load();
  const mine = points((i) => i % Number(processes) === Number(shard));
  const file = `${out}/${shard}.bulk`;
  writeFileSync(file, "");
  for (let i = 0; i < mine.length; i += 500) {
    const batch = mine.slice(i, i + 500);
    const vectors = new Float32Array(batch.length * DIM);
    // One at a time: q8 scales by the largest value in a batch, so a batch
    // would make a vector depend on its neighbours.
    for (const [j, p] of batch.entries()) {
      const { data } = await embed(`${p.title}. ${p.passage}`, { pooling: "mean", normalize: true });
      vectors.set(data, j * DIM);
    }
    appendFileSync(file, block(batch, vectors));
    console.log(`${shard}: ${i + batch.length} of ${mine.length} passages`);
  }
}

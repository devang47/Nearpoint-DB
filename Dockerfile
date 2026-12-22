# Nearpoint server for Linux (docs/adr/0015).
#   docker build -t nearpoint .
#   docker run -p 127.0.0.1:7700:7700 -v nearpoint:/data nearpoint
# The movie search demo is the `demo` target: see demo/README.md.
FROM rust:1.98.1-slim-trixie AS build
WORKDIR /src
COPY . .
# .cargo/config.toml (target-cpu=native) is left out by .dockerignore: the
# image must run on other CPUs than the one that built it. So is
# rust-toolchain.toml: the base image has that toolchain already.
RUN cargo build --release --locked -p server --bin server --bin demo

FROM debian:trixie-slim AS base
LABEL org.opencontainers.image.source=https://github.com/devang47/Nearpoint-DB
RUN useradd --system --uid 10001 nearpoint && install -d -o nearpoint /data
USER nearpoint
ENV NEARPOINT_DATA_DIR=/data NEARPOINT_BIND=0.0.0.0:7700
EXPOSE 7700

# Serves one page and one search over a data directory baked into the image,
# passed as the build context `movies`.
FROM base AS demo
COPY --from=build /src/target/release/demo /usr/local/bin/demo
COPY --from=movies --chown=nearpoint . /data
CMD ["demo"]

FROM base
COPY --from=build /src/target/release/server /usr/local/bin/nearpoint
VOLUME /data
CMD ["nearpoint"]

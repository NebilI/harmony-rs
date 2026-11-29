# Linux dev/check image for harmony-rs: R + CRAN harmony (for parity) + Rust 1.89.
FROM rocker/r-ver:4.5.2

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl build-essential gfortran pkg-config \
        libblas-dev liblapack-dev qpdf \
    && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain 1.89.0 --no-modify-path \
    && rustc --version

# rocker pins CRAN to a dated snapshot, which can lag behind the Harmony 2.x the
# parity harness targets; install from the current repository instead.
RUN Rscript -e 'options(repos = c(CRAN = "https://p3m.dev/cran/__linux__/noble/latest")); install.packages(c("jsonlite", "testthat", "ggplot2", "Rcpp", "RcppArmadillo", "RcppProgress", "RhpcBLASctl", "harmony"), Ncpus = parallel::detectCores())' \
    && Rscript -e 'stopifnot(packageVersion("harmony") >= "2.0.4", requireNamespace("testthat"))'

WORKDIR /work

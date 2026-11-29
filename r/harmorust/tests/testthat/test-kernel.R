has_kernel <- function() {
  tryCatch(
    {
      .find_harmorust_bin()
      TRUE
    },
    error = function(e) FALSE
  )
}

test_that("installed package ships a harmorust CLI", {
  skip_if_not(has_kernel(), "harmorust CLI is not on PATH or in the package bin")
  bin <- .find_harmorust_bin()
  expect_true(file.exists(bin))
})

test_that("RunHarmony returns a same-shaped embedding", {
  skip_if_not(has_kernel(), "harmorust CLI is not available")
  set.seed(1)
  n <- 40L
  pcs <- cbind(rnorm(n), rnorm(n))
  batch <- rep(c("A", "B"), each = 20L)
  pcs[batch == "B", 1] <- pcs[batch == "B", 1] + 2
  out <- RunHarmony(
    pcs,
    batch,
    nclust = 2,
    max_iter = 3,
    early_stop = FALSE,
    verbose = FALSE
  )
  expect_equal(dim(out), dim(pcs))
  expect_false(anyNA(out))
})

test_that("CLI inherits thread count without changing the caller's environment", {
  previous <- Sys.getenv("RAYON_NUM_THREADS", unset = NA_character_)
  on.exit({
    if (is.na(previous)) Sys.unsetenv("RAYON_NUM_THREADS") else
      Sys.setenv(RAYON_NUM_THREADS = previous)
  }, add = TRUE)

  tmp_in <- tempfile()
  tmp_out <- tempfile()
  tmp_err <- tempfile()
  on.exit(unlink(c(tmp_in, tmp_out, tmp_err)), add = TRUE)
  file.create(tmp_in)
  rscript <- file.path(R.home("bin"), if (.Platform$OS.type == "windows") "Rscript.exe" else "Rscript")
  args <- c("-e", shQuote('cat(Sys.getenv("RAYON_NUM_THREADS"), "\\n", sep = "")'))

  for (original in c(NA_character_, "7")) {
    if (is.na(original)) Sys.unsetenv("RAYON_NUM_THREADS") else
      Sys.setenv(RAYON_NUM_THREADS = original)
    status <- .run_harmorust_cli(rscript, args, tmp_in, tmp_out, tmp_err, 2L)
    expect_identical(as.integer(status), 0L)
    expect_identical(readLines(tmp_out), "2")
    expect_identical(Sys.getenv("RAYON_NUM_THREADS", unset = NA_character_), original)
  }
})

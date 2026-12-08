# Golden-file generator for test_category_fit_matches_mgcv. Called by
# scripts/generate_categorical_test_data.py:
#
#     Rscript scripts/generate_categorical_test_data.R <in.json> <out.json>
#
# Fits three Poisson models on the data and the pgam_jax spline matrices in
# <in.json>:
#
#     randomcategory:        y ~ s(a, bs = "re")
#     fixedcategory_smooth:  y ~ a + Xs, with Xs penalized through paraPen
#     randomcategory_smooth: y ~ s(a, bs = "re") + Xs, with Xs penalized through paraPen
#
# Each model is fit once for each pgam_jax method, with the mgcv function that
# optimizes the same criterion:
#
#     laplace_reml: gam(method = "REML"). For Poisson, this is the
#                   Laplace-approximate REML, optimized directly.
#     pql_reml:     bam(method = "fREML"). For Poisson, bam runs PQL. At each IRLS
#                   step, it selects the smoothing parameters by the REML of the
#                   working model, with the scale fixed at 1.
#
# The convergence tolerances are tighter than the mgcv defaults, so the mgcv
# results are more accurate than the test tolerances. Every warning is an error,
# so a fit that did not converge stops the script. (bam reports that it did not
# converge only through a warning.)
#
# Writes the results and the R and mgcv versions to <out.json>. The category
# coefficients and the log smoothing parameters are in the pgam_jax order: category
# first, then the spline penalties in the order of <in.json>. `digits = I(17)`
# means 17 significant digits, which round-trips doubles through text.

library(mgcv)
library(jsonlite)

options(warn = 2)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("usage: <in.json> <out.json>")
d <- fromJSON(args[1])

levels <- d$levels
n_levels <- length(levels)
a <- factor(d$a, levels = levels)
# FixedCategory drops the last column, so the last level is the reference.
contrasts(a) <- contr.treatment(levels, base = n_levels)
y <- d$y
Xs <- as.matrix(d$Xs)
S <- lapply(seq_len(dim(d$S)[1]), function(i) d$S[i, , ])

# conv.tol = 1e-11 makes the outer Newton iteration of gam fail with a step failure
# on fixedcategory_smooth, so 1e-10 is the tightest value that converges.
gam_control <- gam.control(epsilon = 1e-12, newton = list(conv.tol = 1e-10))
bam_control <- gam.control(epsilon = 1e-12)

cases <- list(
  randomcategory = list(
    formula = y ~ s(a, bs = "re"), category = "random", with_smooth = FALSE
  ),
  fixedcategory_smooth = list(
    formula = y ~ a + Xs, category = "fixed", with_smooth = TRUE
  ),
  randomcategory_smooth = list(
    formula = y ~ s(a, bs = "re") + Xs, category = "random", with_smooth = TRUE
  )
)

fit_model <- function(case, method) {
  para_pen <- if (case$with_smooth) list(Xs = S) else NULL
  if (method == "laplace_reml") {
    fit <- gam(
      case$formula,
      paraPen = para_pen, family = poisson, method = "REML", control = gam_control
    )
    if (fit$outer.info$conv != "full convergence") {
      stop("gam did not converge: ", fit$outer.info$conv)
    }
  } else if (method == "pql_reml") {
    fit <- bam(
      case$formula,
      paraPen = para_pen, family = poisson, method = "fREML", control = bam_control
    )
  } else {
    stop("unknown method: ", method)
  }
  fit
}

summarize <- function(case, fit) {
  n_sp <- length(fit$sp)
  if (case$category == "random") {
    category_coef <- coef(fit)[paste0("s(a).", seq_len(n_levels))]
    # paraPen smoothing parameters come first in fit$sp. The s(a) term is the only
    # smooth term, so its smoothing parameter is last.
    sp <- fit$sp[c(n_sp, seq_len(n_sp - 1))]
  } else if (case$category == "fixed") {
    category_coef <- coef(fit)[paste0("a", levels[-n_levels])]
    sp <- fit$sp
  } else {
    stop("unknown category: ", case$category)
  }
  stopifnot(
    n_sp == (case$category == "random") + case$with_smooth * length(S),
    length(category_coef) > 0,
    !anyNA(category_coef)
  )
  list(
    formula = paste(deparse(formula(fit)), collapse = " "),
    category_coef = unname(category_coef),
    fitted = unname(fitted(fit)),
    edf = sum(fit$edf),
    log_sp = I(unname(log(sp)))
  )
}

methods <- c("laplace_reml", "pql_reml")
out <- list(
  mgcv_version = as.character(packageVersion("mgcv")),
  r_version = paste(R.version$major, R.version$minor, sep = "."),
  cases = lapply(cases, function(case) {
    results <- lapply(methods, function(method) summarize(case, fit_model(case, method)))
    setNames(results, methods)
  })
)
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE), args[2])

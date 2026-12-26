# University ranking scores: which model predicts them, and why?
# Run from the repository root:  Rscript R/analysis.R

library(randomForest)
library(ggplot2)

SEED <- 42
dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

# ---- 1. Load and clean -------------------------------------------------------

path <- "data/World University Rankings.csv"
if (!file.exists(path)) stop("Dataset not found. See data/README.md")
raw <- read.csv(path, na.strings = c("n/a", "NA", ""), encoding = "UTF-8")
stopifnot(nrow(raw) == 2673)

components <- c("scores_teaching", "scores_research", "scores_citations",
                "scores_industry_income", "scores_international_outlook")
for (col in components) raw[[col]] <- as.numeric(raw[[col]])

raw$students     <- as.numeric(gsub(",", "", raw$stats_number_students))
raw$intl_pct     <- as.numeric(sub("%", "", raw$stats_pc_intl_students))
raw$female_pct   <- as.numeric(sub(":.*", "", raw$stats_female_male_ratio))
raw$staff_ratio  <- raw$stats_student_staff_ratio

# overall_score is an exact number for the top universities, a band such as
# "9.7-22.7" for the rest, and missing for unranked ones.
score    <- gsub("[^0-9.]+", "-", raw$overall_score, useBytes = TRUE)
is_band  <- !is.na(score) & grepl("-", score)
is_exact <- !is.na(score) & !is_band
raw$overall <- NA_real_
raw$overall[is_exact] <- as.numeric(score[is_exact])
raw$band_low <- raw$band_high <- NA_real_
raw$band_low[is_band]  <- as.numeric(sub("-.*", "", score[is_band]))
raw$band_high[is_band] <- as.numeric(sub(".*-", "", score[is_band]))

exact  <- raw[is_exact, ]
banded <- raw[is_band, ]
cat("Rows:", nrow(raw), "| exact score:", nrow(exact),
    "| band only:", nrow(banded), "| unranked:", sum(is.na(score)), "\n\n")

# ---- 2. Compare models with 10-fold cross-validation ------------------------

rmse <- function(a, p) sqrt(mean((a - p)^2))
mae  <- function(a, p) mean(abs(a - p))
r2   <- function(a, p) 1 - sum((a - p)^2) / sum((a - mean(a))^2)

set.seed(SEED)
fold <- sample(rep(1:10, length.out = nrow(exact)))

cross_validate <- function(data, features, method) {
  f <- reformulate(features, "overall")
  pred <- numeric(nrow(data))
  for (k in 1:10) {
    train <- data[fold != k, ]
    set.seed(SEED + k)
    model <- if (method == "lm") lm(f, train) else randomForest(f, train, ntree = 500)
    pred[fold == k] <- predict(model, data[fold == k, ])
  }
  pred
}

original <- c(components, "member_level", "staff_ratio")
profile  <- c("students", "staff_ratio", "intl_pct", "female_pct")
stopifnot(!anyNA(exact[components]))
exact$female_pct[is.na(exact$female_pct)] <- median(exact$female_pct, na.rm = TRUE)

runs <- list(
  list("Component scores", "Linear regression", original, "lm"),
  list("Component scores", "Random forest",     original, "rf"),
  list("University profile only", "Linear regression", profile, "lm"),
  list("University profile only", "Random forest",     profile, "rf"))
preds <- lapply(runs, function(r) cross_validate(exact, r[[3]], r[[4]]))
comparison <- do.call(rbind, Map(function(r, p) data.frame(
  features = r[[1]], model = r[[2]],
  RMSE = rmse(exact$overall, p), MAE = mae(exact$overall, p),
  R2 = r2(exact$overall, p)), runs, preds))
print(comparison, digits = 4)
write.csv(comparison, "results/model_comparison.csv", row.names = FALSE)

# ---- 3. Why linear regression wins: it recovers the ranking formula ---------

formula_model <- lm(reformulate(components, "overall"), exact)
weights <- data.frame(component = components,
                      estimated_weight = coef(formula_model)[components],
                      confint(formula_model)[components, ], row.names = NULL)
names(weights)[3:4] <- c("ci_low", "ci_high")
cat("\nIntercept:", round(coef(formula_model)[1], 4),
    "| sum of weights:", round(sum(weights$estimated_weight), 4), "\n")
print(weights, digits = 4)
write.csv(weights, "results/estimated_weights.csv", row.names = FALSE)

# ---- 4. Test on universities the model never saw ----------------------------
# Banded universities have component scores but no exact overall score, and score
# lower than any university used in training, so this is an extrapolation test.

rf_model <- { set.seed(SEED); randomForest(reformulate(original, "overall"), exact, ntree = 500) }
inside <- function(p, tol = 0.05) p >= banded$band_low - tol & p <= banded$band_high + tol
banded$lm_pred <- predict(formula_model, banded)
banded$rf_pred <- predict(rf_model, banded)
bands <- data.frame(model = c("Linear regression", "Random forest"),
                    universities = nrow(banded),
                    inside_band = c(sum(inside(banded$lm_pred)), sum(inside(banded$rf_pred))))
bands$share <- bands$inside_band / bands$universities
cat("\nTraining range:", range(exact$overall), "| band range:",
    min(banded$band_low), "to", max(banded$band_high), "\n")
print(bands, digits = 4)
write.csv(bands, "results/band_test.csv", row.names = FALSE)

# ---- 5. Figures --------------------------------------------------------------

theme_set(theme_minimal(base_size = 13))
colours <- c("Linear regression" = "#2a5f9e", "Random forest" = "#d9782d")

cv <- rbind(data.frame(actual = exact$overall, predicted = preds[[1]], model = "Linear regression"),
            data.frame(actual = exact$overall, predicted = preds[[2]], model = "Random forest"))
p1 <- ggplot(cv, aes(actual, predicted, colour = model)) +
  geom_abline(linetype = "dashed", colour = "grey50") +
  geom_point(alpha = 0.6) + facet_wrap(~model) +
  scale_colour_manual(values = colours, guide = "none") +
  labs(title = "Linear regression predicts scores almost exactly",
       subtitle = "10-fold cross-validated predictions, 201 universities",
       x = "Actual overall score", y = "Predicted overall score")
ggsave("figures/actual_vs_predicted.png", p1, width = 9, height = 4.8, dpi = 160, bg = "white")

mid <- (banded$band_low + banded$band_high) / 2
bt <- rbind(data.frame(mid, predicted = banded$lm_pred, model = "Linear regression"),
            data.frame(mid, predicted = banded$rf_pred, model = "Random forest"))
limits <- unique(data.frame(mid, low = banded$band_low, high = banded$band_high))
p2 <- ggplot(bt, aes(mid, predicted, colour = model)) +
  geom_point(alpha = 0.35, size = 1.3, position = position_jitter(width = 0.5, height = 0, seed = 1)) +
  geom_errorbar(data = limits, aes(x = mid, ymin = low, ymax = high), inherit.aes = FALSE,
                width = 1.6, linewidth = 0.7) +
  facet_wrap(~model) + scale_colour_manual(values = colours, guide = "none") +
  labs(title = "Only linear regression works outside its training range",
       subtitle = "Black bars show each published score band. Dots are model predictions.",
       x = "Middle of published band", y = "Predicted overall score")
ggsave("figures/band_test.png", p2, width = 9, height = 4.8, dpi = 160, bg = "white")



#include "model.h"
#include "utils.h"


static float normalize_value(float v, float minv, float maxv) {
    if (v < minv) v = minv;
    if (v > maxv) v = maxv;
    if (maxv <= minv) return 0.0f;
    return (v - minv) / (maxv - minv);
}


static float sigmoid(float z) {
    return 1.0f / (1.0f + expf(-z));
}

static float clamp_range(float v, float minv, float maxv) {
    if (v < minv) return minv;
    if (v > maxv) return maxv;
    return v;
}

static float dot4(const float *w, float x1, float x2, float x3, float x4, float b) {
    return w[0] * x1 + w[1] * x2 + w[2] * x3 + w[3] * x4 + b;
}

static float predict_reg_norm(const RegressionModel *reg, float x1, float x2, float x3, float x4) {
    return dot4(reg->weights, x1, x2, x3, x4, reg->bias);
}

static float predict_clf_norm(const ClassifierModel *clf, float x1, float x2, float x3, float x4) {
    return sigmoid(dot4(clf->weights, x1, x2, x3, x4, clf->bias));
}


int model_init(Model *model, float learning_rate, int kmeans_k, int kmeans_iters) {
    int i, j;
    if (!model) return 1;

    model->reg.weights[0] = 0.0f;
    model->reg.weights[1] = 0.0f;
    model->reg.weights[2] = 0.0f;
    model->reg.weights[3] = 0.0f;
    model->reg.bias = 0.0f;
    model->reg.learning_rate = learning_rate;
    model->reg.epochs_trained = 0;
    model->reg.final_loss = 0.0f;
    model->reg.total_scale = 1.0f;
    for (i = 0; i < 4; i++) {
        model->reg.min_feat[i] = 0.0f;
        model->reg.max_feat[i] = 1.0f;
    }

    model->clf.weights[0] = 0.0f;
    model->clf.weights[1] = 0.0f;
    model->clf.weights[2] = 0.0f;
    model->clf.weights[3] = 0.0f;
    model->clf.bias = 0.0f;
    model->clf.learning_rate = learning_rate;
    model->clf.epochs_trained = 0;
    model->clf.final_loss = 0.0f;
    for (i = 0; i < 4; i++) {
        model->clf.min_feat[i] = 0.0f;
        model->clf.max_feat[i] = 1.0f;
    }

    model->cluster.k = kmeans_k;
    model->cluster.iterations = kmeans_iters;
    for (i = 0; i < 3; i++) {
        model->cluster.min_feat[i] = 0.0f;
        model->cluster.max_feat[i] = 1.0f;
    }
    for (i = 0; i < 3; i++) {
        for (j = 0; j < 3; j++) {
            model->cluster.centroids[i][j] = 0.0f;
        }
    }

    model->test_mae = 0.0f;
    model->test_accuracy = 0.0f;
    model->tp = model->tn = model->fp = model->fn = 0;
    model->trained_at = 0;
    return 0;
}

float model_predict_exam(const Model *model, float cat_total, float formative, float attendance) {
    float x1 = normalize_value(cat_total, model->reg.min_feat[0], model->reg.max_feat[0]);
    float x2 = normalize_value(formative, model->reg.min_feat[1], model->reg.max_feat[1]);
    float x3 = normalize_value(cat_total + formative, model->reg.min_feat[2], model->reg.max_feat[2]);
    float x4 = normalize_value(attendance, model->reg.min_feat[3], model->reg.max_feat[3]);
    {
        float pred = predict_reg_norm(&model->reg, x1, x2, x3, x4);
        if (model->cluster.max_feat[2] > model->cluster.min_feat[2]) {
            pred = clamp_range(pred, model->cluster.min_feat[2], model->cluster.max_feat[2]);
        }
        return pred;
    }
}


float model_predict_pass_prob(const Model *model, float cat_total, float formative, float attendance) {
    float x1 = normalize_value(cat_total, model->clf.min_feat[0], model->clf.max_feat[0]);
    float x2 = normalize_value(formative, model->clf.min_feat[1], model->clf.max_feat[1]);
    float x3 = normalize_value(cat_total + formative, model->clf.min_feat[2], model->clf.max_feat[2]);
    float x4 = normalize_value(attendance, model->clf.min_feat[3], model->clf.max_feat[3]);
    return predict_clf_norm(&model->clf, x1, x2, x3, x4);
}


int model_predict_cluster(const Model *model, float cat_total, float formative, float exam) {
    int k;
    float best_dist = 1.0e30f;
    int best = 0;
    float x1 = normalize_value(cat_total, model->cluster.min_feat[0], model->cluster.max_feat[0]);
    float x2 = normalize_value(formative, model->cluster.min_feat[1], model->cluster.max_feat[1]);
    float x3 = normalize_value(exam, model->cluster.min_feat[2], model->cluster.max_feat[2]);

    for (k = 0; k < model->cluster.k; k++) {
        float d1 = x1 - model->cluster.centroids[k][0];
        float d2 = x2 - model->cluster.centroids[k][1];
        float d3 = x3 - model->cluster.centroids[k][2];
        float dist = d1 * d1 + d2 * d2 + d3 * d3;
        if (dist < best_dist) {
            best_dist = dist;
            best = k;
        }
    }
    return best;
}

static void compute_minmax(const Dataset *ds, float *min_cat, float *max_cat, float *min_form, float *max_form, float *min_sum, float *max_sum, float *min_exam, float *max_exam, float *min_att, float *max_att, float *max_total) {
    int i;
    *min_cat = 1.0e9f; *max_cat = -1.0e9f;
    *min_form = 1.0e9f; *max_form = -1.0e9f;
    *min_sum = 1.0e9f; *max_sum = -1.0e9f;
    *min_exam = 1.0e9f; *max_exam = -1.0e9f;
    *min_att = 1.0e9f; *max_att = -1.0e9f;
    *max_total = -1.0e9f;

    for (i = 0; i < ds->count; i++) {
        float cat = ds->records[i].cat_total;
        float form = ds->records[i].formative;
        float sum = cat + form;
        float exam = ds->records[i].exam;
        float att = ds->records[i].attendance;
        if (cat < *min_cat) *min_cat = cat;
        if (cat > *max_cat) *max_cat = cat;
        if (form < *min_form) *min_form = form;
        if (form > *max_form) *max_form = form;
        if (sum < *min_sum) *min_sum = sum;
        if (sum > *max_sum) *max_sum = sum;
        if (exam < *min_exam) *min_exam = exam;
        if (exam > *max_exam) *max_exam = exam;
        if (att < *min_att) *min_att = att;
        if (att > *max_att) *max_att = att;
        if (ds->records[i].total > *max_total) *max_total = ds->records[i].total;
    }
}

static void train_regression(const Dataset *train, RegressionModel *reg, const Settings *settings, float min_cat, float max_cat, float min_form, float max_form, float min_sum, float max_sum, float min_att, float max_att, int verbose) {
    int epoch, i;
    float lr = settings->learning_rate;
    float loss = 0.0f;
    int update_step = 1;
    int bar_width = 20;

    reg->min_feat[0] = min_cat; reg->max_feat[0] = max_cat;
    reg->min_feat[1] = min_form; reg->max_feat[1] = max_form;
    reg->min_feat[2] = min_sum; reg->max_feat[2] = max_sum;
    reg->min_feat[3] = min_att; reg->max_feat[3] = max_att;

    if (settings->epochs >= 100) {
        update_step = settings->epochs / 100;
    }
    {
        int cols = terminal_width();
        if (cols >= 100) bar_width = 30;
        else if (cols >= 80) bar_width = 24;
        else if (cols < 60) bar_width = 12;
    }

    for (epoch = 1; epoch <= settings->epochs; epoch++) {
        float grad_w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float grad_b = 0.0f;
        loss = 0.0f;

        for (i = 0; i < train->count; i++) {
            float x1 = normalize_value(train->records[i].cat_total, min_cat, max_cat);
            float x2 = normalize_value(train->records[i].formative, min_form, max_form);
            float x3 = normalize_value(train->records[i].cat_total + train->records[i].formative, min_sum, max_sum);
            float x4 = normalize_value(train->records[i].attendance, min_att, max_att);
            float y = train->records[i].exam;
            float yhat = predict_reg_norm(reg, x1, x2, x3, x4);
            float diff = yhat - y;

            grad_w[0] += diff * x1;
            grad_w[1] += diff * x2;
            grad_w[2] += diff * x3;
            grad_w[3] += diff * x4;
            grad_b += diff;
            loss += 0.5f * diff * diff;
        }

        grad_w[0] /= (float)train->count;
        grad_w[1] /= (float)train->count;
        grad_w[2] /= (float)train->count;
        grad_w[3] /= (float)train->count;
        grad_b /= (float)train->count;
        loss /= (float)train->count;

        reg->weights[0] -= lr * grad_w[0];
        reg->weights[1] -= lr * grad_w[1];
        reg->weights[2] -= lr * grad_w[2];
        reg->weights[3] -= lr * grad_w[3];
        reg->bias -= lr * grad_b;

        if (verbose == 1 && (epoch % 100 == 0)) {
            printf("Epoch %d - MSE: %.6f\n", epoch, loss);
        } else if (verbose == 2 && (epoch % update_step == 0)) {
            printf("\r");
            print_progress_bar((float)epoch / (float)settings->epochs, bar_width);
            fflush(stdout);
        }
    }

    if (verbose == 2) {
        printf("\n");
    }

    reg->epochs_trained = settings->epochs;
    reg->final_loss = loss;
}

static void train_classifier(const Dataset *train, ClassifierModel *clf, const Settings *settings, float min_cat, float max_cat, float min_form, float max_form, float min_sum, float max_sum, float min_att, float max_att, float total_scale) {
    int epoch, i;
    float lr = settings->learning_rate;
    float loss = 0.0f;
    const float eps = 1.0e-7f;

    clf->min_feat[0] = min_cat; clf->max_feat[0] = max_cat;
    clf->min_feat[1] = min_form; clf->max_feat[1] = max_form;
    clf->min_feat[2] = min_sum; clf->max_feat[2] = max_sum;
    clf->min_feat[3] = min_att; clf->max_feat[3] = max_att;

    for (epoch = 1; epoch <= settings->epochs; epoch++) {
        float grad_w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float grad_b = 0.0f;
        loss = 0.0f;

        for (i = 0; i < train->count; i++) {
            float x1 = normalize_value(train->records[i].cat_total, min_cat, max_cat);
            float x2 = normalize_value(train->records[i].formative, min_form, max_form);
            float x3 = normalize_value(train->records[i].cat_total + train->records[i].formative, min_sum, max_sum);
            float x4 = normalize_value(train->records[i].attendance, min_att, max_att);
            float y = (train->records[i].total * total_scale >= PASS_MARK && train->records[i].attendance >= MIN_ATTENDANCE) ? 1.0f : 0.0f;
            float yhat = predict_clf_norm(clf, x1, x2, x3, x4);
            float diff = yhat - y;

            grad_w[0] += diff * x1;
            grad_w[1] += diff * x2;
            grad_w[2] += diff * x3;
            grad_w[3] += diff * x4;
            grad_b += diff;
            loss += -(y * logf(yhat + eps) + (1.0f - y) * logf(1.0f - yhat + eps));
        }

        grad_w[0] /= (float)train->count;
        grad_w[1] /= (float)train->count;
        grad_w[2] /= (float)train->count;
        grad_w[3] /= (float)train->count;
        grad_b /= (float)train->count;
        loss /= (float)train->count;

        clf->weights[0] -= lr * grad_w[0];
        clf->weights[1] -= lr * grad_w[1];
        clf->weights[2] -= lr * grad_w[2];
        clf->weights[3] -= lr * grad_w[3];
        clf->bias -= lr * grad_b;
    }

    clf->epochs_trained = settings->epochs;
    clf->final_loss = loss;
}

static void train_kmeans(const Dataset *train, ClusterModel *cluster, float min_cat, float max_cat, float min_form, float max_form, float min_exam, float max_exam) {
    int i, k, iter;
    int k_used = cluster->k;

    if (k_used < 2) k_used = 2;
    if (k_used > 3) k_used = 3;
    cluster->k = k_used;

    cluster->min_feat[0] = min_cat; cluster->max_feat[0] = max_cat;
    cluster->min_feat[1] = min_form; cluster->max_feat[1] = max_form;
    cluster->min_feat[2] = min_exam; cluster->max_feat[2] = max_exam;

    for (k = 0; k < k_used; k++) {
        int idx = k % train->count;
        cluster->centroids[k][0] = normalize_value(train->records[idx].cat_total, min_cat, max_cat);
        cluster->centroids[k][1] = normalize_value(train->records[idx].formative, min_form, max_form);
        cluster->centroids[k][2] = normalize_value(train->records[idx].exam, min_exam, max_exam);
    }

    for (iter = 0; iter < cluster->iterations; iter++) {
        float sum[3][3] = {{0}};
        int count[3] = {0, 0, 0};

        for (i = 0; i < train->count; i++) {
            float x1 = normalize_value(train->records[i].cat_total, min_cat, max_cat);
            float x2 = normalize_value(train->records[i].formative, min_form, max_form);
            float x3 = normalize_value(train->records[i].exam, min_exam, max_exam);
            float best_dist = 1.0e30f;
            int best = 0;

            for (k = 0; k < k_used; k++) {
                float d1 = x1 - cluster->centroids[k][0];
                float d2 = x2 - cluster->centroids[k][1];
                float d3 = x3 - cluster->centroids[k][2];
                float dist = d1 * d1 + d2 * d2 + d3 * d3;
                if (dist < best_dist) {
                    best_dist = dist;
                    best = k;
                }
            }

            sum[best][0] += x1;
            sum[best][1] += x2;
            sum[best][2] += x3;
            count[best] += 1;
        }

        for (k = 0; k < k_used; k++) {
            if (count[k] > 0) {
                cluster->centroids[k][0] = sum[k][0] / count[k];
                cluster->centroids[k][1] = sum[k][1] / count[k];
                cluster->centroids[k][2] = sum[k][2] / count[k];
            }
        }
    }
}


int train_model(const Dataset *ds, Model *model, const Settings *settings, int verbose) {
    Dataset train, test;
    float min_cat, max_cat, min_form, max_form, min_sum, max_sum, min_exam, max_exam, min_att, max_att, max_total;

    if (!ds || !model || !settings || ds->count <= 2) {
        fprintf(stderr, "train_model: invalid arguments.\n");
        return 1;
    }

    srand((unsigned int)time(NULL));
    if (dataset_split(ds, &train, &test, settings->test_split) != 0) {
        fprintf(stderr, "train_model: dataset split failed.\n");
        return 1;
    }

    compute_minmax(&train, &min_cat, &max_cat, &min_form, &max_form, &min_sum, &max_sum, &min_exam, &max_exam, &min_att, &max_att, &max_total);

    model_init(model, settings->learning_rate, settings->kmeans_k, settings->kmeans_iters);
    model->reg.total_scale = (max_total > 0.0f) ? (100.0f / max_total) : 1.0f;

    train_regression(&train, &model->reg, settings, min_cat, max_cat, min_form, max_form, min_sum, max_sum, min_att, max_att, verbose);
    train_classifier(&train, &model->clf, settings, min_cat, max_cat, min_form, max_form, min_sum, max_sum, min_att, max_att, model->reg.total_scale);
    train_kmeans(&train, &model->cluster, min_cat, max_cat, min_form, max_form, min_exam, max_exam);

    model->test_mae = 0.0f;
    model->test_accuracy = 0.0f;
    model->tp = model->tn = model->fp = model->fn = 0;
    {
        int i;
        float mae = 0.0f;
        int correct = 0;
        for (i = 0; i < test.count; i++) {
            float pred_exam = model_predict_exam(model, test.records[i].cat_total, test.records[i].formative, test.records[i].attendance);
            float diff = pred_exam - test.records[i].exam;
            if (diff < 0) diff = -diff;
            mae += diff;

            {
                float prob = model_predict_pass_prob(model, test.records[i].cat_total, test.records[i].formative, test.records[i].attendance);
                int pred = (prob >= settings->threshold) ? 1 : 0;
                int actual = (test.records[i].total * model->reg.total_scale >= PASS_MARK && test.records[i].attendance >= MIN_ATTENDANCE) ? 1 : 0;
                if (pred == actual) correct++;
                if (pred == 1 && actual == 1) model->tp++;
                else if (pred == 0 && actual == 0) model->tn++;
                else if (pred == 1 && actual == 0) model->fp++;
                else if (pred == 0 && actual == 1) model->fn++;
            }
        }
        model->test_mae = mae / (float)test.count;
        model->test_accuracy = (float)correct / (float)test.count;
    }

    model->trained_at = time(NULL);

    dataset_free(&train);
    dataset_free(&test);
    return 0;
}


int save_model(const char *filename, const Model *model) {
    FILE *fp;
    if (!filename || !model) {
        fprintf(stderr, "save_model: invalid arguments.\n");
        return 1;
    }
    fp = fopen(filename, "wb");
    if (!fp) {
        fprintf(stderr, "save_model: unable to open file '%s'.\n", filename);
        return 1;
    }
    if (fwrite(model, sizeof(Model), 1, fp) != 1) {
        fprintf(stderr, "save_model: write failed.\n");
        fclose(fp);
        return 1;
    }
    fclose(fp);
    return 0;
}


int load_model(const char *filename, Model *model) {
    FILE *fp;
    if (!filename || !model) {
        fprintf(stderr, "load_model: invalid arguments.\n");
        return 1;
    }
    fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "load_model: unable to open file '%s'.\n", filename);
        return 1;
    }
    if (fread(model, sizeof(Model), 1, fp) != 1) {
        fprintf(stderr, "load_model: read failed.\n");
        fclose(fp);
        return 1;
    }
    fclose(fp);
    return 0;
}


static const char *cluster_label_for_index(const Model *model, int idx) {
    float exam_vals[3];
    int k;
    int min_i = 0, max_i = 0;
    for (k = 0; k < model->cluster.k; k++) {
        float v = model->cluster.centroids[k][2];
        float exam = model->cluster.min_feat[2] + v * (model->cluster.max_feat[2] - model->cluster.min_feat[2]);
        exam_vals[k] = exam;
        if (exam_vals[k] < exam_vals[min_i]) min_i = k;
        if (exam_vals[k] > exam_vals[max_i]) max_i = k;
    }
    if (idx == min_i) return "High Risk";
    if (idx == max_i) return "Low Risk";
    return "Medium Risk";
}

const char *model_cluster_label(const Model *model, int cluster_index) {
    if (!model) return "Unknown";
    if (cluster_index < 0 || cluster_index >= model->cluster.k) return "Unknown";
    return cluster_label_for_index(model, cluster_index);
}

void model_reg_explain(const Model *model, float cat_total, float formative, float attendance, float contrib[4], float *bias) {
    float x1 = normalize_value(cat_total, model->reg.min_feat[0], model->reg.max_feat[0]);
    float x2 = normalize_value(formative, model->reg.min_feat[1], model->reg.max_feat[1]);
    float x3 = normalize_value(cat_total + formative, model->reg.min_feat[2], model->reg.max_feat[2]);
    float x4 = normalize_value(attendance, model->reg.min_feat[3], model->reg.max_feat[3]);
    contrib[0] = model->reg.weights[0] * x1;
    contrib[1] = model->reg.weights[1] * x2;
    contrib[2] = model->reg.weights[2] * x3;
    contrib[3] = model->reg.weights[3] * x4;
    if (bias) *bias = model->reg.bias;
}

void print_model_info(const Model *model) {
    int k;
    char *tstr;
    if (!model) return;

    printf("Regression weights: [%.6f, %.6f, %.6f, %.6f]\n",
           model->reg.weights[0], model->reg.weights[1], model->reg.weights[2], model->reg.weights[3]);
    printf("Regression bias: %.6f\n", model->reg.bias);
    printf("Regression MSE: %.6f\n", model->reg.final_loss);

    printf("Classifier weights: [%.6f, %.6f, %.6f, %.6f]\n",
           model->clf.weights[0], model->clf.weights[1], model->clf.weights[2], model->clf.weights[3]);
    printf("Classifier bias: %.6f\n", model->clf.bias);
    printf("Classifier loss: %.6f\n", model->clf.final_loss);

    printf("Test MAE: %.3f\n", model->test_mae);
    printf("Test accuracy: %.2f%%\n", model->test_accuracy * 100.0f);
    printf("Confusion matrix (TP TN FP FN): %d %d %d %d\n", model->tp, model->tn, model->fp, model->fn);

    printf("K-Means clusters: %d (iters %d)\n", model->cluster.k, model->cluster.iterations);
    for (k = 0; k < model->cluster.k; k++) {
        printf("  C%d centroid: [%.3f, %.3f, %.3f] -> %s\n", k + 1,
               model->cluster.centroids[k][0],
               model->cluster.centroids[k][1],
               model->cluster.centroids[k][2],
               cluster_label_for_index(model, k));
    }

    printf("Total scale: %.4f\n", model->reg.total_scale);
    if (model->trained_at != 0) {
        tstr = ctime(&model->trained_at);
        if (tstr) {
            printf("Trained at: %s", tstr);
        }
    }
}

int model_write_report(const char *filename, const Model *model) {
    FILE *fp;
    int k;
    char *tstr;
    if (!filename || !model) return 1;
    fp = fopen(filename, "w");
    if (!fp) return 1;

    fprintf(fp, "NeuralCore Evaluation Report\n");
    fprintf(fp, "============================\n");
    if (model->trained_at != 0) {
        tstr = ctime(&model->trained_at);
        if (tstr) fprintf(fp, "Trained at: %s", tstr);
    }
    fprintf(fp, "\nRegression:\n");
    fprintf(fp, "  Weights: [%.6f, %.6f, %.6f, %.6f]\n",
            model->reg.weights[0], model->reg.weights[1], model->reg.weights[2], model->reg.weights[3]);
    fprintf(fp, "  Bias: %.6f\n", model->reg.bias);
    fprintf(fp, "  MSE: %.6f\n", model->reg.final_loss);

    fprintf(fp, "\nClassifier:\n");
    fprintf(fp, "  Weights: [%.6f, %.6f, %.6f, %.6f]\n",
            model->clf.weights[0], model->clf.weights[1], model->clf.weights[2], model->clf.weights[3]);
    fprintf(fp, "  Bias: %.6f\n", model->clf.bias);
    fprintf(fp, "  Loss: %.6f\n", model->clf.final_loss);

    fprintf(fp, "\nEvaluation:\n");
    fprintf(fp, "  Test MAE: %.3f\n", model->test_mae);
    fprintf(fp, "  Test Accuracy: %.2f%%\n", model->test_accuracy * 100.0f);
    fprintf(fp, "  Confusion Matrix (TP TN FP FN): %d %d %d %d\n", model->tp, model->tn, model->fp, model->fn);

    fprintf(fp, "\nClusters (K-Means):\n");
    fprintf(fp, "  K: %d, Iters: %d\n", model->cluster.k, model->cluster.iterations);
    for (k = 0; k < model->cluster.k; k++) {
        fprintf(fp, "  C%d centroid: [%.3f, %.3f, %.3f] -> %s\n", k + 1,
                model->cluster.centroids[k][0],
                model->cluster.centroids[k][1],
                model->cluster.centroids[k][2],
                cluster_label_for_index(model, k));
    }

    fclose(fp);
    return 0;
}

int model_write_demo_summary(const char *filename, const Model *model) {
    FILE *fp;
    int k;
    if (!filename || !model) return 1;
    fp = fopen(filename, "w");
    if (!fp) return 1;

    fprintf(fp, "NEURAL CORE // Academic Risk Assessment\n");
    fprintf(fp, "--------------------------------------\n");
    fprintf(fp, "Model Status: READY\n");
    fprintf(fp, "Test Accuracy: %.2f%%\n", model->test_accuracy * 100.0f);
    fprintf(fp, "Test MAE (Exam): %.2f\n", model->test_mae);
    fprintf(fp, "Pass Rule: scaled_total >= %.0f AND attendance >= %.0f\n", PASS_MARK, MIN_ATTENDANCE);
    fprintf(fp, "\nRisk Clusters:\n");
    for (k = 0; k < model->cluster.k; k++) {
        fprintf(fp, "  C%d -> %s\n", k + 1, cluster_label_for_index(model, k));
    }
    fprintf(fp, "\nOutputs:\n");
    fprintf(fp, "  - Predicted Exam Score\n");
    fprintf(fp, "  - Pass Probability\n");
    fprintf(fp, "  - Risk Cluster Label\n");

    fclose(fp);
    return 0;
}

int model_write_narrative_report(const char *filename, const Model *model, int sample_count) {
    FILE *fp;
    if (!filename || !model) return 1;
    fp = fopen(filename, "w");
    if (!fp) return 1;

    fprintf(fp, "NeuralCore Narrative Report\n");
    fprintf(fp, "===========================\n");
    fprintf(fp, "This run trained a hybrid model on %d student records to predict exam performance\n", sample_count);
    fprintf(fp, "and classify pass/fail risk. The system combines linear regression, logistic regression,\n");
    fprintf(fp, "and k-means clustering to surface both scores and risk categories.\n\n");

    fprintf(fp, "Performance Summary:\n");
    fprintf(fp, "- Test MAE (Exam): %.2f\n", model->test_mae);
    fprintf(fp, "- Test Accuracy (Pass/Fail): %.2f%%\n", model->test_accuracy * 100.0f);
    fprintf(fp, "- Confusion Matrix (TP TN FP FN): %d %d %d %d\n", model->tp, model->tn, model->fp, model->fn);
    fprintf(fp, "- Pass Rule: scaled_total >= %.0f and attendance >= %.0f\n", PASS_MARK, MIN_ATTENDANCE);
    fprintf(fp, "\nRisk Clusters:\n");
    fprintf(fp, "C1=%s, C2=%s, C3=%s (labels derived from exam centroids)\n",
            cluster_label_for_index(model, 0),
            cluster_label_for_index(model, 1),
            cluster_label_for_index(model, 2));

    fprintf(fp, "\nInterpretation:\n");
    fprintf(fp, "Lower risk clusters generally reflect higher exam predictions and stronger formative\n");
    fprintf(fp, "performance. Attendance contributes directly to both regression and classification models.\n");

    fclose(fp);
    return 0;
}

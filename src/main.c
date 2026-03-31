

#include "menu.h"
#include "model.h"
#include "dataset.h"
#include "utils.h"


static void print_usage(const char *prog) {
    fprintf(stderr, "Usage:\n");
    fprintf(stderr, "  %s --train <data.(csv|pdf)> <model.bin>\n", prog);
    fprintf(stderr, "  %s --predict <model.bin> <cat_total> <formative> <attendance> [--demo]\n", prog);
    fprintf(stderr, "  %s --info <model.bin>\n", prog);
    fprintf(stderr, "  %s --batch <model.bin> <input.csv> <results.csv>\n", prog);
}


static int parse_float(const char *s, float *out) {
    char *end;
    float v = strtof(s, &end);
    if (end == s) return 1;
    while (*end && isspace((unsigned char)*end)) end++;
    if (*end != '\0') return 1;
    *out = v;
    return 0;
}

static int has_ext(const char *path, const char *ext) {
    size_t lp, le;
    if (!path || !ext) return 0;
    lp = strlen(path);
    le = strlen(ext);
    if (lp < le) return 0;
    return strcmp(path + (lp - le), ext) == 0;
}


static int run_train(const char *data_path, const char *model_path, Settings *settings) {
    Dataset ds;
    Model model;

    dataset_init(&ds);
    if (has_ext(data_path, ".pdf")) {
        if (dataset_load_pdf(data_path, &ds) != 0) {
            dataset_free(&ds);
            return 1;
        }
    } else {
        if (dataset_load_csv(data_path, &ds) != 0) {
            dataset_free(&ds);
            return 1;
        }
    }

    if (train_model(&ds, &model, settings, 1) != 0) {
        dataset_free(&ds);
        return 1;
    }

    if (save_model(model_path, &model) != 0) {
        dataset_free(&ds);
        return 1;
    }

    printf("Final MSE: %.6f\n", model.reg.final_loss);
    {
        char ts[32];
        char report_name[64];
        char demo_name[64];
        char narrative_name[64];
        format_timestamp(ts, sizeof(ts), time(NULL));
        snprintf(report_name, sizeof(report_name), "evaluation_report_%s.txt", ts);
        if (model_write_report(report_name, &model) == 0) {
            printf("Report saved: %s\n", report_name);
        }
        snprintf(narrative_name, sizeof(narrative_name), "narrative_report_%s.txt", ts);
        if (model_write_narrative_report(narrative_name, &model, ds.count) == 0) {
            printf("Narrative saved: %s\n", narrative_name);
        }
        if (settings->demo_mode) {
            snprintf(demo_name, sizeof(demo_name), "demo_summary_%s.txt", ts);
            if (model_write_demo_summary(demo_name, &model) == 0) {
                printf("Demo summary saved: %s\n", demo_name);
            }
        }
    }
    dataset_free(&ds);
    return 0;
}


static int run_predict(const char *model_path, const char *s_cat, const char *s_form, const char *s_att, Settings *settings) {
    Model model;
    float cat_total, formative, attendance;
    float pred_exam;
    (void)settings;

    if (load_model(model_path, &model) != 0) {
        return 1;
    }
    if (parse_float(s_cat, &cat_total) != 0 ||
        parse_float(s_form, &formative) != 0 ||
        parse_float(s_att, &attendance) != 0) {
        fprintf(stderr, "Invalid numeric input.\n");
        return 1;
    }
    if (attendance < 0.0f) attendance = 0.0f;
    if (attendance > 100.0f) attendance = 100.0f;

    pred_exam = model_predict_exam(&model, cat_total, formative, attendance);
    {
        float contrib[4];
        float bias = 0.0f;
        float total = cat_total + formative + pred_exam;
        float total_scaled = total * model.reg.total_scale;
        int pass = (total_scaled >= PASS_MARK) && (attendance >= MIN_ATTENDANCE);
        float pass_prob = model_predict_pass_prob(&model, cat_total, formative, attendance);
        int clf_pass = (pass_prob >= settings->threshold);
        int cluster = model_predict_cluster(&model, cat_total, formative, pred_exam);
        const char *cluster_label = model_cluster_label(&model, cluster);
        model_reg_explain(&model, cat_total, formative, attendance, contrib, &bias);
        if (settings->demo_mode) {
            printf("=== PREDICTION SUMMARY ===\n");
            printf("CAT: %.2f  Formative: %.2f  Attendance: %.2f\n", cat_total, formative, attendance);
            printf("Predicted Exam: %.2f\n", pred_exam);
            printf("Projected Total: %.2f (%.2f/100)\n", total, total_scaled);
            printf("Pass Probability: %.2f\n", pass_prob);
            printf("Risk Cluster: C%d (%s)\n", cluster + 1, cluster_label);
            printf("Decision: %s\n", pass ? "PASS" : "FAIL");
            printf("Rule: total>=%.0f AND attendance>=%.0f\n", PASS_MARK, MIN_ATTENDANCE);
            return 0;
        }
        printf("Predicted Exam: %.2f\n", pred_exam);
        printf("Projected Total: %.2f (scaled %.2f/100)\n", total, total_scaled);
        printf("Pass Probability: %.2f\n", pass_prob);
        printf("Classifier Decision: %s (threshold %.2f)\n", clf_pass ? "Pass" : "Fail", settings->threshold);
        printf("Risk Cluster: C%d (%s)\n", cluster + 1, cluster_label);
        printf("Classification: %s\n", pass ? "Pass" : "Fail");
        printf("Explainability (regression):\n");
        printf("  CAT   contrib: %.4f\n", contrib[0]);
        printf("  Form contrib: %.4f\n", contrib[1]);
        printf("  Sum  contrib: %.4f\n", contrib[2]);
        printf("  Att  contrib: %.4f\n", contrib[3]);
        printf("  Bias contrib: %.4f\n", bias);
    }
    return 0;
}


static int run_info(const char *model_path) {
    Model model;
    if (load_model(model_path, &model) != 0) return 1;
    print_model_info(&model);
    return 0;
}


static int parse_csv_line(char *line, char **fields, int max_fields) {
    int count = 0;
    int in_quotes = 0;
    char *p = line;
    char *start = line;

    while (*p) {
        if (*p == '"') {
            in_quotes = !in_quotes;
        } else if (*p == ',' && !in_quotes) {
            *p = '\0';
            if (count < max_fields) fields[count++] = start;
            start = p + 1;
        }
        p++;
    }
    if (count < max_fields) fields[count++] = start;
    return count;
}


static int run_batch(const char *model_path, const char *test_path, const char *out_path, Settings *settings) {
    Model model;
    FILE *in;
    FILE *out;
    char line[MAX_LINE_LEN];
    int line_num = 0;
    (void)settings;

    if (load_model(model_path, &model) != 0) return 1;

    in = fopen(test_path, "r");
    if (!in) {
        fprintf(stderr, "Unable to open input file '%s'.\n", test_path);
        return 1;
    }
    out = fopen(out_path, "w");
    if (!out) {
        fprintf(stderr, "Unable to open results file '%s'.\n", out_path);
        fclose(in);
        return 1;
    }

    fprintf(out, "reg_no,cat_total,formative,attendance,pred_exam,pass_prob,cluster,cluster_label,scaled_total,classification\n");

    while (fgets(line, sizeof(line), in)) {
        char *fields[MAX_FIELDS];
        int field_count;
        float cat_total, formative, attendance;
        float pred_exam;
        float total_scaled;
        float pass_prob;
        int cluster;
        const char *cls;
        const char *cluster_label;
        char reg_no[32] = "";

        line_num++;
        if (line_num == 1 && strstr(line, "cat_total")) {
            continue;
        }
        if (line[0] == '\0' || line[0] == '\n' || line[0] == '\r') {
            continue;
        }

        field_count = parse_csv_line(line, fields, MAX_FIELDS);
        if (field_count < 2) continue;

        if (field_count >= 3) {
            strncpy(reg_no, fields[0], sizeof(reg_no) - 1);
            reg_no[sizeof(reg_no) - 1] = '\0';
            cat_total = strtof(fields[1], NULL);
            formative = strtof(fields[2], NULL);
            attendance = (field_count >= 4) ? strtof(fields[3], NULL) : 100.0f;
        } else {
            continue;
        }

        pred_exam = model_predict_exam(&model, cat_total, formative, attendance);
        pass_prob = model_predict_pass_prob(&model, cat_total, formative, attendance);
        cluster = model_predict_cluster(&model, cat_total, formative, pred_exam);
        cluster_label = model_cluster_label(&model, cluster);
        total_scaled = (cat_total + formative + pred_exam) * model.reg.total_scale;
        cls = (total_scaled >= PASS_MARK && attendance >= MIN_ATTENDANCE) ? "Pass" : "Fail";

        fprintf(out, "%s,%.2f,%.2f,%.2f,%.2f,%.2f,C%d,%s,%.2f,%s\n",
                reg_no, cat_total, formative, attendance, pred_exam, pass_prob, cluster + 1, cluster_label, total_scaled, cls);
    }

    fclose(in);
    fclose(out);
    return 0;
}

int main(int argc, char **argv) {
    Settings settings;
    settings.learning_rate = DEFAULT_LEARNING_RATE;
    settings.epochs = DEFAULT_EPOCHS;
    settings.threshold = DEFAULT_THRESHOLD;
    settings.test_split = DEFAULT_TEST_SPLIT;
    settings.kmeans_k = DEFAULT_KMEANS_K;
    settings.kmeans_iters = DEFAULT_KMEANS_ITERS;
    settings.demo_mode = 0;

    if (argc == 1) {
        return menu_run(&settings);
    }

    if (argc >= 2 && strcmp(argv[1], "--train") == 0) {
        if (argc != 4) {
            print_usage(argv[0]);
            return 1;
        }
        return run_train(argv[2], argv[3], &settings);
    }

    if (argc >= 2 && strcmp(argv[1], "--predict") == 0) {
        if (argc < 6 || argc > 7) {
            print_usage(argv[0]);
            return 1;
        }
        if (argc == 7 && strcmp(argv[6], "--demo") == 0) {
            settings.demo_mode = 1;
        }
        return run_predict(argv[2], argv[3], argv[4], argv[5], &settings);
    }

    if (argc >= 2 && strcmp(argv[1], "--info") == 0) {
        if (argc != 3) {
            print_usage(argv[0]);
            return 1;
        }
        return run_info(argv[2]);
    }

    if (argc >= 2 && strcmp(argv[1], "--batch") == 0) {
        if (argc != 5) {
            print_usage(argv[0]);
            return 1;
        }
        return run_batch(argv[2], argv[3], argv[4], &settings);
    }

    print_usage(argv[0]);
    return 1;
}

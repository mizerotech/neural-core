

#include "menu.h"
#include "utils.h"
#include "dataset.h"
#include "model.h"

static void print_banner(void) {
    printf(CLR_GREEN_BRIGHT "╔════════════════════════════════════╗\n" CLR_RESET);
    printf(CLR_GREEN_BRIGHT "║" CLR_RESET "   " CLR_BOLD "NEURAL CORE" CLR_RESET "                      " CLR_GREEN_BRIGHT "║\n" CLR_RESET);
    printf(CLR_GREEN_BRIGHT "║" CLR_RESET "   " CLR_DIM "Academic Risk Assessment" CLR_RESET "          " CLR_GREEN_BRIGHT "║\n" CLR_RESET);
    printf(CLR_GREEN_BRIGHT "╚════════════════════════════════════╝\n" CLR_RESET);
}


static void print_menu(int selected) {
    const char *items[] = {
        "[1] Train Model    :: Load CSV -> Train -> Save",
        "[2] Predict        :: Enter marks -> Output result",
        "[3] Model Info     :: Weights, accuracy, stats",
        "[4] Manage Data    :: List, add sample, export",
        "[5] Settings       :: Learning rate, epochs, threshold",
        "[6] Help           :: Usage + dataset format",
        "[0] Exit"
    };
    int i;
    for (i = 0; i < 7; i++) {
        if (i == selected) {
            printf(CLR_GREEN_BRIGHT "> %s" CLR_RESET "\n", items[i]);
        } else {
            printf(CLR_DIM "  %s" CLR_RESET "\n", items[i]);
        }
    }
    printf("\n" CLR_DIM "Type a number (1-6 or 0) then press Enter" CLR_RESET "\n");
    printf(CLR_GREEN_BRIGHT "> " CLR_RESET);
}


static int parse_int(const char *s, int *out) {
    char *end;
    long v = strtol(s, &end, 10);
    if (end == s) return 1;
    while (*end && isspace((unsigned char)*end)) end++;
    if (*end != '\0') return 1;
    *out = (int)v;
    return 0;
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


static int file_exists(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (fp) {
        fclose(fp);
        return 1;
    }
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

static int export_predictions_dataset(Model *model, const Dataset *ds, const char *output_path) {
    FILE *out;
    out = fopen(output_path, "w");
    if (!out) {
        printf(CLR_RED "Unable to open output file.\n" CLR_RESET);
        return 1;
    }

    fprintf(out, "reg_no,cat_total,formative,attendance,pred_exam,pass_prob,cluster,cluster_label,scaled_total,classification\n");

    if (ds && ds->records) {
        int i;
        for (i = 0; i < ds->count; i++) {
            const Student *s = &ds->records[i];
            float pred_exam = model_predict_exam(model, s->cat_total, s->formative, s->attendance);
            float pass_prob = model_predict_pass_prob(model, s->cat_total, s->formative, s->attendance);
            int cluster = model_predict_cluster(model, s->cat_total, s->formative, pred_exam);
            const char *cluster_label = model_cluster_label(model, cluster);
            float total_scaled = (s->cat_total + s->formative + pred_exam) * model->reg.total_scale;
            const char *cls = (total_scaled >= PASS_MARK && s->attendance >= MIN_ATTENDANCE) ? "Pass" : "Fail";

            fprintf(out, "%s,%.2f,%.2f,%.2f,%.2f,%.2f,C%d,%s,%.2f,%s\n",
                    s->reg_no, s->cat_total, s->formative, s->attendance, pred_exam, pass_prob, cluster + 1, cluster_label, total_scaled, cls);
        }
    }

    fclose(out);
    printf(CLR_GREEN "Predictions exported to %s\n" CLR_RESET, output_path);
    return 0;
}


static int confirm_action(const char *msg) {
    char buf[16];
    printf("%s (y/n): ", msg);
    if (read_line(buf, sizeof(buf)) != 0) return 0;
    return (buf[0] == 'y' || buf[0] == 'Y');
}


static void show_loading(const char *label) {
    int i;
    printf("%s ", label);
    for (i = 0; i < 20; i++) {
        printf(".");
        fflush(stdout);
        sleep_ms(30);
    }
    printf("\n");
}


static void list_records(const Dataset *ds) {
    int i;
    int limit = ds->count < 10 ? ds->count : 10;
    printf(CLR_CYAN "%-5s %-12s %-8s %-10s %-8s %-8s\n" CLR_RESET,
           "#", "reg_no", "cat", "formative", "exam", "att");
    for (i = 0; i < limit; i++) {
        printf("%-5d %-12s %-8.2f %-10.2f %-8.2f %-8.2f\n",
               i + 1,
               ds->records[i].reg_no,
               ds->records[i].cat_total,
               ds->records[i].formative,
               ds->records[i].exam,
               ds->records[i].attendance);
    }
    printf("Displayed %d of %d records.\n", limit, ds->count);
}


static int manage_data_menu(Dataset *ds, Model *model, int *model_loaded, int *dataset_loaded, int *dataset_normalized, const Settings *settings) {
    char buf[MAX_PATH_LEN];
    int choice = -1;
    (void)settings;

    while (1) {
        printf("\nManage Data:\n");
        printf("  [1] Load CSV/PDF\n");
        printf("  [2] List Records (first 10)\n");
        printf("  [3] Add Sample\n");
        printf("  [4] Export CSV\n");
        printf("  [5] Export Predictions\n");
        printf("  [6] Risk Dashboard (Top 10)\n");
        printf("  [0] Back\n");
        printf("> ");

        if (read_line(buf, sizeof(buf)) != 0) return 1;
        if (parse_int(buf, &choice) != 0) {
            printf(CLR_RED "Invalid choice.\n" CLR_RESET);
            continue;
        }

        if (choice == 0) return 0;
        if (choice == 1) {
            printf("Data path (CSV or PDF): ");
            if (read_line(buf, sizeof(buf)) != 0 || buf[0] == '\0') {
                printf(CLR_RED "Invalid path.\n" CLR_RESET);
                continue;
            }
            dataset_free(ds);
            if (dataset_init(ds) != 0) return 1;
            if (has_ext(buf, ".pdf")) {
                if (dataset_load_pdf(buf, ds) != 0) {
                    printf(CLR_RED "Failed to load dataset.\n" CLR_RESET);
                    continue;
                }
            } else {
                if (dataset_load_csv(buf, ds) != 0) {
                    printf(CLR_RED "Failed to load dataset.\n" CLR_RESET);
                    continue;
                }
            }
            *dataset_loaded = 1;
            *dataset_normalized = 0;
            printf(CLR_GREEN "Loaded %d records.\n" CLR_RESET, ds->count);
        } else if (choice == 2) {
            if (!*dataset_loaded) {
                printf(CLR_YELLOW "No dataset loaded.\n" CLR_RESET);
                continue;
            }
            list_records(ds);
        } else if (choice == 3) {
            Student s;
            if (!*dataset_loaded) {
                printf(CLR_YELLOW "Load a dataset first.\n" CLR_RESET);
                continue;
            }
            printf("reg_no: ");
            if (read_line(buf, sizeof(buf)) != 0 || buf[0] == '\0') {
                printf(CLR_RED "Invalid reg_no.\n" CLR_RESET);
                continue;
            }
            strncpy(s.reg_no, buf, sizeof(s.reg_no) - 1);
            s.reg_no[sizeof(s.reg_no) - 1] = '\0';
            printf("CAT total: ");
            if (read_line(buf, sizeof(buf)) != 0 || parse_float(buf, &s.cat_total) != 0) {
                printf(CLR_RED "Invalid CAT total.\n" CLR_RESET);
                continue;
            }
            printf("Formative: ");
            if (read_line(buf, sizeof(buf)) != 0 || parse_float(buf, &s.formative) != 0) {
                printf(CLR_RED "Invalid formative.\n" CLR_RESET);
                continue;
            }
            printf("Exam: ");
            if (read_line(buf, sizeof(buf)) != 0 || parse_float(buf, &s.exam) != 0) {
                printf(CLR_RED "Invalid exam.\n" CLR_RESET);
                continue;
            }
            printf("Attendance (0-100): ");
            if (read_line(buf, sizeof(buf)) != 0 || parse_float(buf, &s.attendance) != 0) {
                printf(CLR_RED "Invalid attendance.\n" CLR_RESET);
                continue;
            }
            s.total = s.cat_total + s.formative + s.exam;
            if (ds->count >= ds->capacity) {
                int new_cap = (ds->capacity == 0) ? 128 : ds->capacity * 2;
                Student *tmp = (Student *)realloc(ds->records, (size_t)new_cap * sizeof(Student));
                if (!tmp) {
                    printf(CLR_RED "Memory allocation failed.\n" CLR_RESET);
                    return 1;
                }
                ds->records = tmp;
                ds->capacity = new_cap;
            }
            ds->records[ds->count++] = s;
            *dataset_normalized = 0;
            printf(CLR_GREEN "Sample added. Total records: %d\n" CLR_RESET, ds->count);
        } else if (choice == 4) {
            if (!*dataset_loaded) {
                printf(CLR_YELLOW "No dataset loaded.\n" CLR_RESET);
                continue;
            }
            printf("Export path: ");
            if (read_line(buf, sizeof(buf)) != 0 || buf[0] == '\0') {
                printf(CLR_RED "Invalid path.\n" CLR_RESET);
                continue;
            }
            if (dataset_save_csv(buf, ds) != 0) {
                printf(CLR_RED "Export failed.\n" CLR_RESET);
                continue;
            }
            printf(CLR_GREEN "Exported to %s\n" CLR_RESET, buf);
        } else if (choice == 5) {
            char in_path[MAX_PATH_LEN];
            char out_path[MAX_PATH_LEN];
            Dataset temp;
            if (!*model_loaded) {
                printf("Model path: ");
                if (read_line(buf, sizeof(buf)) != 0 || buf[0] == '\0') {
                    printf(CLR_RED "Invalid path.\n" CLR_RESET);
                    continue;
                }
                if (load_model(buf, model) != 0) {
                    printf(CLR_RED "Load model failed.\n" CLR_RESET);
                    continue;
                }
                *model_loaded = 1;
            }
            printf("Input CSV path: ");
            if (read_line(in_path, sizeof(in_path)) != 0 || in_path[0] == '\0') {
                printf(CLR_RED "Invalid path.\n" CLR_RESET);
                continue;
            }
            printf("Output CSV path: ");
            if (read_line(out_path, sizeof(out_path)) != 0 || out_path[0] == '\0') {
                printf(CLR_RED "Invalid path.\n" CLR_RESET);
                continue;
            }
            dataset_init(&temp);
            if (has_ext(in_path, ".pdf")) {
                if (dataset_load_pdf(in_path, &temp) != 0) {
                    printf(CLR_RED "Failed to load input data.\n" CLR_RESET);
                    dataset_free(&temp);
                    continue;
                }
            } else {
                if (dataset_load_csv(in_path, &temp) != 0) {
                    printf(CLR_RED "Failed to load input data.\n" CLR_RESET);
                    dataset_free(&temp);
                    continue;
                }
            }
            export_predictions_dataset(model, &temp, out_path);
            dataset_free(&temp);
        } else if (choice == 6) {
            int i, j, n;
            if (!*dataset_loaded) {
                printf(CLR_YELLOW "Load a dataset first.\n" CLR_RESET);
                continue;
            }
            if (!*model_loaded) {
                printf("Model path: ");
                if (read_line(buf, sizeof(buf)) != 0 || buf[0] == '\0') {
                    printf(CLR_RED "Invalid path.\n" CLR_RESET);
                    continue;
                }
                if (load_model(buf, model) != 0) {
                    printf(CLR_RED "Load model failed.\n" CLR_RESET);
                    continue;
                }
                *model_loaded = 1;
            }
            n = ds->count < 10 ? ds->count : 10;
            {
                float scores[512];
                int idxs[512];
                int count = ds->count;
                if (count > 512) count = 512;
                for (i = 0; i < count; i++) {
                    float pred_exam = model_predict_exam(model, ds->records[i].cat_total, ds->records[i].formative, ds->records[i].attendance);
                    float total_scaled = (ds->records[i].cat_total + ds->records[i].formative + pred_exam) * model->reg.total_scale;
                    scores[i] = total_scaled;
                    idxs[i] = i;
                }
             
                for (i = 0; i < count - 1; i++) {
                    for (j = i + 1; j < count; j++) {
                        if (scores[j] < scores[i]) {
                            float ts = scores[i]; scores[i] = scores[j]; scores[j] = ts;
                            int ti = idxs[i]; idxs[i] = idxs[j]; idxs[j] = ti;
                        }
                    }
                }
                printf(CLR_CYAN "%-5s %-12s %-10s %-10s %-10s %-10s\n" CLR_RESET,
                       "#", "reg_no", "cat", "formative", "att", "scaled");
                for (i = 0; i < n && i < count; i++) {
                    const Student *s = &ds->records[idxs[i]];
                    printf("%-5d %-12s %-10.2f %-10.2f %-10.2f %-10.2f\n",
                           i + 1, s->reg_no, s->cat_total, s->formative, s->attendance, scores[i]);
                }
            }
        } else {
            printf(CLR_RED "Invalid choice.\n" CLR_RESET);
        }
    }
}


static void show_help(void) {
    printf(CLR_GREEN_BRIGHT "NEURALCORE HELP\n" CLR_RESET);
    printf(CLR_DIM "- Train: Load CSV/PDF with reg_no, cat_total, formative, exam (attendance optional).\n" CLR_RESET);
    printf(CLR_DIM "- Predict: Enter CAT total, formative, and attendance to predict exam.\n" CLR_RESET);
    printf(CLR_DIM "- Info: Shows regression MSE, classifier loss, MAE, accuracy, and clusters.\n" CLR_RESET);
    printf(CLR_DIM "- Data Ops: Load, list, add, export datasets, and export predictions.\n" CLR_RESET);
    printf(CLR_DIM "- Report: evaluation_report.txt is saved after training.\n" CLR_RESET);
}

static void wait_for_enter(void) {
    char buf[8];
    printf(CLR_DIM "Press Enter to continue..." CLR_RESET);
    read_line(buf, sizeof(buf));
}


int menu_run(Settings *settings) {
    char input[64];
    int selected = 0;
    Dataset ds;
    Model model;
    int model_loaded = 0;
    int dataset_loaded = 0;
    int dataset_normalized = 0;

    if (!settings) return 1;
    dataset_init(&ds);

    while (1) {
        clear_screen();
        print_banner();
        print_menu(selected);

        if (read_line(input, sizeof(input)) != 0) {
            dataset_free(&ds);
            return 1;
        }

        if (input[0] == '\0') {
            continue;
        }

        if (input[0] == '\x1b' && input[1] == '[') {
            if (input[2] == 'A') {
                selected = (selected + 6) % 7;
                continue;
            } else if (input[2] == 'B') {
                selected = (selected + 1) % 7;
                continue;
            }
        }

        if (input[0] >= '0' && input[0] <= '6') {
            selected = (input[0] == '0') ? 6 : (input[0] - '1');
        } else {
            printf(CLR_RED "Invalid choice. Use 0-6.\n" CLR_RESET);
            sleep_ms(700);
            continue;
        }

        if (selected == 0) {
            char data_path[MAX_PATH_LEN];
            char model_path[MAX_PATH_LEN];
            clear_screen();
            print_banner();
            printf("Data path (CSV or PDF): ");
            if (read_line(data_path, sizeof(data_path)) != 0 || data_path[0] == '\0') {
                printf(CLR_RED "Invalid path.\n" CLR_RESET);
                sleep_ms(800);
                continue;
            }
            printf("Model output path: ");
            if (read_line(model_path, sizeof(model_path)) != 0 || model_path[0] == '\0') {
                printf(CLR_RED "Invalid path.\n" CLR_RESET);
                sleep_ms(800);
                continue;
            }
            if (file_exists(model_path)) {
                if (!confirm_action("Model exists. Overwrite")) {
                    continue;
                }
            }
            dataset_free(&ds);
            dataset_init(&ds);
            if (has_ext(data_path, ".pdf")) {
                if (dataset_load_pdf(data_path, &ds) != 0) {
                    sleep_ms(1200);
                    continue;
                }
            } else {
                if (dataset_load_csv(data_path, &ds) != 0) {
                    sleep_ms(1200);
                    continue;
                }
            }
            dataset_loaded = 1;
            dataset_normalized = 1;

            show_loading("Training");
            if (train_model(&ds, &model, settings, 2) != 0) {
                sleep_ms(1200);
                continue;
            }
            model_loaded = 1;
            if (save_model(model_path, &model) != 0) {
                sleep_ms(1200);
                continue;
            }
            {
                char ts[32];
                char report_name[64];
                char demo_name[64];
                char narrative_name[64];
                format_timestamp(ts, sizeof(ts), time(NULL));
                snprintf(report_name, sizeof(report_name), "evaluation_report_%s.txt", ts);
                if (model_write_report(report_name, &model) == 0) {
                    printf(CLR_GREEN "Report saved: %s\n" CLR_RESET, report_name);
                }
                snprintf(narrative_name, sizeof(narrative_name), "narrative_report_%s.txt", ts);
                if (model_write_narrative_report(narrative_name, &model, ds.count) == 0) {
                    printf(CLR_GREEN "Narrative saved: %s\n" CLR_RESET, narrative_name);
                }
                if (settings->demo_mode) {
                    snprintf(demo_name, sizeof(demo_name), "demo_summary_%s.txt", ts);
                    if (model_write_demo_summary(demo_name, &model) == 0) {
                        printf(CLR_GREEN "Demo summary saved: %s\n" CLR_RESET, demo_name);
                    }
                }
            }
            typewriter(CLR_GREEN "Training complete. Model saved.\n" CLR_RESET, 5);
            wait_for_enter();
        } else if (selected == 1) {
            char buf[MAX_PATH_LEN];
            float cat_total, formative, attendance;
            float pred_exam;

            clear_screen();
            print_banner();
            if (!model_loaded) {
                printf("Model path: ");
                if (read_line(buf, sizeof(buf)) != 0 || buf[0] == '\0') {
                    printf(CLR_RED "Invalid path.\n" CLR_RESET);
                    sleep_ms(800);
                    continue;
                }
                if (load_model(buf, &model) != 0) {
                    printf(CLR_RED "Run [1] Train first.\n" CLR_RESET);
                    sleep_ms(1200);
                    continue;
                }
                model_loaded = 1;
            }

            printf("CAT total: ");
            if (read_line(buf, sizeof(buf)) != 0 || parse_float(buf, &cat_total) != 0) {
                printf(CLR_RED "Invalid CAT total.\n" CLR_RESET);
                sleep_ms(800);
                continue;
            }
            printf("Formative: ");
            if (read_line(buf, sizeof(buf)) != 0 || parse_float(buf, &formative) != 0) {
                printf(CLR_RED "Invalid formative.\n" CLR_RESET);
                sleep_ms(800);
                continue;
            }
            printf("Attendance (0-100): ");
            if (read_line(buf, sizeof(buf)) != 0 || parse_float(buf, &attendance) != 0) {
                printf(CLR_RED "Invalid attendance.\n" CLR_RESET);
                sleep_ms(800);
                continue;
            }
            if (attendance < 0.0f) attendance = 0.0f;
            if (attendance > 100.0f) attendance = 100.0f;

            show_loading("Predicting");
            pred_exam = model_predict_exam(&model, cat_total, formative, attendance);
            {
                float contrib[4];
                float bias = 0.0f;
                float total = cat_total + formative + pred_exam;
                float total_scaled = total * model.reg.total_scale;
                int pass = (total_scaled >= PASS_MARK) && (attendance >= MIN_ATTENDANCE);
                int cluster = model_predict_cluster(&model, cat_total, formative, pred_exam);
                const char *cluster_label = model_cluster_label(&model, cluster);
                float pass_prob = model_predict_pass_prob(&model, cat_total, formative, attendance);
                int clf_pass = (pass_prob >= settings->threshold);
                model_reg_explain(&model, cat_total, formative, attendance, contrib, &bias);
                if (settings->demo_mode) {
                    printf(CLR_GREEN_BRIGHT "=== PREDICTION SUMMARY ===\n" CLR_RESET);
                    printf("CAT: %.2f  Formative: %.2f  Attendance: %.2f\n", cat_total, formative, attendance);
                    printf("Predicted Exam: %.2f\n", pred_exam);
                    printf("Projected Total: %.2f (%.2f/100)\n", total, total_scaled);
                    printf("Pass Probability: %.2f\n", pass_prob);
                    printf("Risk Cluster: C%d (%s)\n", cluster + 1, cluster_label);
                    printf("Decision: %s\n", pass ? "PASS" : "FAIL");
                    printf("Rule: total>=%.0f AND attendance>=%.0f\n", PASS_MARK, MIN_ATTENDANCE);
                } else {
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
            }
            wait_for_enter();
        } else if (selected == 2) {
            clear_screen();
            print_banner();
            if (!model_loaded) {
                char path[MAX_PATH_LEN];
                printf("Model path: ");
                if (read_line(path, sizeof(path)) != 0 || path[0] == '\0') {
                    printf(CLR_RED "Invalid path.\n" CLR_RESET);
                    sleep_ms(800);
                    continue;
                }
                if (load_model(path, &model) != 0) {
                    printf(CLR_RED "Run [1] Train first.\n" CLR_RESET);
                    sleep_ms(1200);
                    continue;
                }
                model_loaded = 1;
            }
            print_model_info(&model);
            if (!dataset_loaded) {
                printf("Dataset not loaded.\n");
            }
            wait_for_enter();
        } else if (selected == 3) {
            clear_screen();
            print_banner();
            manage_data_menu(&ds, &model, &model_loaded, &dataset_loaded, &dataset_normalized, settings);
        } else if (selected == 4) {
            clear_screen();
            print_banner();
            printf("Current learning rate: %.4f\n", settings->learning_rate);
            printf("Current epochs: %d\n", settings->epochs);
            printf("Current threshold: %.2f\n", settings->threshold);
            printf("Test split: %.2f\n", settings->test_split);
            printf("K-Means k: %d\n", settings->kmeans_k);
            printf("K-Means iters: %d\n", settings->kmeans_iters);
            printf("Demo mode: %s\n", settings->demo_mode ? "ON" : "OFF");
            printf("Update learning rate (blank to keep): ");
            if (read_line(input, sizeof(input)) == 0 && input[0] != '\0') {
                float lr;
                if (parse_float(input, &lr) == 0 && lr > 0.0f) settings->learning_rate = lr;
            }
            printf("Update epochs (blank to keep): ");
            if (read_line(input, sizeof(input)) == 0 && input[0] != '\0') {
                int ep;
                if (parse_int(input, &ep) == 0 && ep > 0) settings->epochs = ep;
            }
            printf("Update threshold (blank to keep): ");
            if (read_line(input, sizeof(input)) == 0 && input[0] != '\0') {
                float th;
                if (parse_float(input, &th) == 0 && th > 0.0f && th < 1.0f) settings->threshold = th;
            }
            printf("Update test split (0-1, blank to keep): ");
            if (read_line(input, sizeof(input)) == 0 && input[0] != '\0') {
                float ts;
                if (parse_float(input, &ts) == 0 && ts > 0.0f && ts < 1.0f) settings->test_split = ts;
            }
            printf("Update K-Means k (2-3, blank to keep): ");
            if (read_line(input, sizeof(input)) == 0 && input[0] != '\0') {
                int k;
                if (parse_int(input, &k) == 0 && k >= 2 && k <= 3) settings->kmeans_k = k;
            }
            printf("Update K-Means iters (blank to keep): ");
            if (read_line(input, sizeof(input)) == 0 && input[0] != '\0') {
                int it;
                if (parse_int(input, &it) == 0 && it > 0) settings->kmeans_iters = it;
            }
            printf("Toggle demo mode (y/n, blank to keep): ");
            if (read_line(input, sizeof(input)) == 0 && input[0] != '\0') {
                if (input[0] == 'y' || input[0] == 'Y') settings->demo_mode = 1;
                else if (input[0] == 'n' || input[0] == 'N') settings->demo_mode = 0;
            }
            printf(CLR_GREEN "Settings updated.\n" CLR_RESET);
            wait_for_enter();
        } else if (selected == 5) {
            clear_screen();
            print_banner();
            show_help();
            wait_for_enter();
        } else if (selected == 6) {
            dataset_free(&ds);
            printf(CLR_YELLOW "Exiting...\n" CLR_RESET);
            return 0;
        }
    }
}

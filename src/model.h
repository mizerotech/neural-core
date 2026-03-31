#ifndef MODEL_H
#define MODEL_H
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "dataset.h"
#include "config.h"

typedef struct {
    float weights[4];
    float bias;
    float learning_rate;
    int epochs_trained;
    float final_loss;
    float min_feat[4];
    float max_feat[4];
    float total_scale;
} RegressionModel;

typedef struct {
    float weights[4];
    float bias;
    float learning_rate;
    int epochs_trained;
    float final_loss;
    float min_feat[4];
    float max_feat[4];
} ClassifierModel;

typedef struct {
    int k;
    int iterations;
    float centroids[3][3];
    float min_feat[3];
    float max_feat[3];
} ClusterModel;

typedef struct {
    RegressionModel reg;
    ClassifierModel clf;
    ClusterModel cluster;
    float test_mae;
    float test_accuracy;
    int tp;
    int tn;
    int fp;
    int fn;
    time_t trained_at;
} Model;

int model_init(Model *model, float learning_rate, int kmeans_k, int kmeans_iters);
float model_predict_exam(const Model *model, float cat_total, float formative, float attendance);
float model_predict_pass_prob(const Model *model, float cat_total, float formative, float attendance);
int model_predict_cluster(const Model *model, float cat_total, float formative, float exam);
const char *model_cluster_label(const Model *model, int cluster_index);
int train_model(const Dataset *ds, Model *model, const Settings *settings, int verbose);
int save_model(const char *filename, const Model *model);
int load_model(const char *filename, Model *model);
void print_model_info(const Model *model);
int model_write_report(const char *filename, const Model *model);
int model_write_demo_summary(const char *filename, const Model *model);
void model_reg_explain(const Model *model, float cat_total, float formative, float attendance, float contrib[4], float *bias);
int model_write_narrative_report(const char *filename, const Model *model, int sample_count);

#endif

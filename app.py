import os
from flask import Flask, render_template, request, jsonify

from load_data import (
    get_data_summary,
    get_duplicate_count,
    get_eda_summary,
    get_columns_metadata,
    get_plot_data
)
from preprocessing import get_feature_metadata
from missing_values import evaluate_imputation_strategies, analyze_missing_values
from logistic_regression import train_logistic_regression
from regularization import run_regularization_experiments
from decision_tree import run_decision_tree_experiments
from RandomForest import run_random_forest_experiments
from model_evaluation import get_master_evaluation

app = Flask(__name__, template_folder="Templates", static_folder="Static")

# In-memory model cache for fast UI page loads
_MODEL_CACHE = {}


def get_cached_missing_values():
    if "missing_values" not in _MODEL_CACHE:
        _MODEL_CACHE["missing_values"] = evaluate_imputation_strategies()
    return _MODEL_CACHE["missing_values"]


def get_cached_logistic_and_reg():
    if "logistic" not in _MODEL_CACHE or "regularization" not in _MODEL_CACHE:
        _MODEL_CACHE["logistic"] = train_logistic_regression()
        _MODEL_CACHE["regularization"] = run_regularization_experiments()
    return _MODEL_CACHE["logistic"], _MODEL_CACHE["regularization"]


def get_cached_decision_tree():
    if "decision_tree" not in _MODEL_CACHE:
        _MODEL_CACHE["decision_tree"] = run_decision_tree_experiments()
    return _MODEL_CACHE["decision_tree"]


def get_cached_random_forest():
    if "random_forest" not in _MODEL_CACHE:
        _MODEL_CACHE["random_forest"] = run_random_forest_experiments()
    return _MODEL_CACHE["random_forest"]


def get_cached_evaluation():
    if "evaluation" not in _MODEL_CACHE:
        _MODEL_CACHE["evaluation"] = get_master_evaluation(save_artifacts=True)
    return _MODEL_CACHE["evaluation"]


# =========================================================================
# FLASK PAGE ROUTE HANDLERS
# =========================================================================

@app.route("/")
def index():
    return render_template(
        "dashboard.html",
        active="dashboard"
    )


@app.route("/data-loading")
def data_loading():
    error = None
    summary = None
    duplicate_count = None

    try:
        summary = get_data_summary()
        duplicate_count = get_duplicate_count()
    except FileNotFoundError as e:
        error = str(e)
    except Exception as e:
        error = f"Unexpected error: {e}"

    return render_template(
        "data_loading.html",
        active="data_loading",
        summary=summary,
        Duplicate_count=duplicate_count,
        error=error
    )


@app.route("/eda")
def eda():
    error = None
    eda_data = None
    columns_meta = None
    initial_plot = None

    try:
        eda_data = get_eda_summary()
        columns_meta = get_columns_metadata()
        initial_plot = get_plot_data(column="CGPA", chart_type="histogram")
    except FileNotFoundError as e:
        error = str(e)
    except Exception as e:
        error = f"Unexpected error: {e}"

    return render_template(
        "eda.html",
        active="eda",
        eda=eda_data,
        columns_meta=columns_meta,
        initial_plot=initial_plot,
        error=error
    )


@app.route("/preprocessing")
def preprocessing_view():
    meta = get_feature_metadata()
    missing_res = get_cached_missing_values()
    return render_template(
        "preprocessing.html",
        active="preprocessing",
        meta=meta,
        missing_res=missing_res
    )


@app.route("/logistic-regression")
def logistic_regression_view():
    lr_res, reg_res = get_cached_logistic_and_reg()
    return render_template(
        "logistic_regression.html",
        active="logistic_regression",
        lr_results=lr_res,
        reg_results=reg_res
    )


@app.route("/decision-tree")
def decision_tree_view():
    dt_res = get_cached_decision_tree()
    return render_template(
        "decision_tree.html",
        active="decision_tree",
        dt_results=dt_res
    )


@app.route("/random-forest")
def random_forest_view():
    rf_res = get_cached_random_forest()
    return render_template(
        "random_forest.html",
        active="random_forest",
        rf_results=rf_res
    )


@app.route("/evaluation")
def evaluation_view():
    eval_data = get_cached_evaluation()
    return render_template(
        "evaluation.html",
        active="evaluation",
        eval_data=eval_data
    )


# =========================================================================
# JSON REST API ENDPOINTS
# =========================================================================

@app.route("/api/plot-data", methods=["GET", "POST"])
def api_plot_data():
    try:
        if request.method == "POST" and request.is_json:
            req_data = request.get_json()
            column = req_data.get("column", "CGPA")
            chart_type = req_data.get("chart_type", "histogram")
        else:
            column = request.args.get("column", "CGPA")
            chart_type = request.args.get("chart_type", "histogram")

        plot_data = get_plot_data(column=column, chart_type=chart_type)
        return jsonify({"success": True, "plot": plot_data})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/models/logistic", methods=["GET"])
def api_logistic():
    try:
        lr_res, reg_res = get_cached_logistic_and_reg()
        return jsonify({
            "success": True,
            "logistic_metrics": lr_res["metrics"],
            "regularization_best": reg_res["best_models_summary"]
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/models/decision-tree", methods=["GET"])
def api_decision_tree():
    try:
        dt_res = get_cached_decision_tree()
        return jsonify({
            "success": True,
            "optimal_depth": dt_res["optimal_depth"],
            "best_alpha": dt_res["best_alpha"],
            "comparison": dt_res["comparison_table"]
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/models/random-forest", methods=["GET"])
def api_random_forest():
    try:
        rf_res = get_cached_random_forest()
        return jsonify({
            "success": True,
            "metrics": rf_res["metrics"],
            "permutation_importance": rf_res["permutation_importance"]
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/evaluation", methods=["GET"])
def api_evaluation():
    try:
        eval_data = get_cached_evaluation()
        return jsonify({
            "success": True,
            "leaderboard": eval_data["leaderboard"],
            "saved_artifacts": eval_data["saved_artifacts"]
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/imputation-comparison", methods=["GET"])
def api_imputation_comparison():
    try:
        missing_res = get_cached_missing_values()
        return jsonify({
            "success": True,
            "selected_strategy": missing_res["selected_strategy"],
            "comparison_table": missing_res["comparison_table"],
            "missing_analysis": missing_res["missing_analysis"],
            "validation_passed": missing_res["validation_passed"]
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
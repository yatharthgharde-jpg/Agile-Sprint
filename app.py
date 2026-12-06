import json
import logging
import os
import re
from io import StringIO
import csv

import joblib
import pandas as pd
import requests
from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from sklearn.metrics import accuracy_score

# Configure logging to stdout
logging.basicConfig(level=logging.INFO)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# === Load Real Project Simulation Dataset === #
try:
    airflow_df = pd.read_csv(os.path.join(BASE_DIR, "data", "sprint_dataset.csv"))
except FileNotFoundError:
    airflow_df = pd.DataFrame(
        columns=["milestone", "total_stories", "completed", "bugs", "completion_rate", "actual_result"]
    )

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
DEFAULT_REPO = "yatharthgharde-jpg/sprint-data"

model = joblib.load(os.path.join(BASE_DIR, "sprint_model.pkl"))

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = "sprint-warning-2026-super-secret"


def _safe_int(val, default=0):
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def get_github_data(repo=DEFAULT_REPO):
    """Fetch open/closed issues from a GitHub repository and map to sprint metrics."""
    url = f"https://api.github.com/repos/{repo}/issues?state=all&per_page=100"
    headers = {"Accept": "application/vnd.github+json"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"token {GITHUB_TOKEN}"

    response = requests.get(url, headers=headers, timeout=10)
    if response.status_code != 200:
        raise RuntimeError(f"GitHub API returned {response.status_code}: {response.text[:160]}")

    issues = response.json()
    if not isinstance(issues, list):
        raise RuntimeError("Unexpected response format from GitHub API.")

    total_stories = 0
    completed = 0
    in_progress = 0
    todo = 0
    high_bugs = 0
    medium_bugs = 0
    low_bugs = 0
    blocked_tasks = 0
    raw_issues_list = []

    for issue in issues:
        if "pull_request" in issue:
            continue

        total_stories += 1

        if issue.get("state") == "closed":
            completed += 1
        elif issue.get("assignee") is not None:
            in_progress += 1
        else:
            todo += 1

        labels = [l["name"].lower() for l in issue.get("labels", [])]
        severity = "Normal"

        if "bug" in labels or any("bug" in l for l in labels):
            if "high" in labels or "critical" in labels or "bug-high" in labels:
                high_bugs += 1
                severity = "High Bug"
            elif "low" in labels or "minor" in labels or "bug-low" in labels:
                low_bugs += 1
                severity = "Low Bug"
            else:
                medium_bugs += 1
                severity = "Medium Bug"

        if "blocked" in labels or "waiting" in labels:
            blocked_tasks += 1
            severity = "Blocked"

        assignee_obj = issue.get("assignee")
        raw_issues_list.append(
            {
                "id": issue.get("number", ""),
                "title": issue.get("title", "Untitled"),
                "state": issue.get("state", "open").capitalize(),
                "assignee": assignee_obj.get("login") if assignee_obj else "Unassigned",
                "labels": [l["name"] for l in issue.get("labels", [])],
                "severity": severity,
            }
        )

    return (
        total_stories,
        completed,
        in_progress,
        todo,
        high_bugs,
        medium_bugs,
        low_bugs,
        blocked_tasks,
        raw_issues_list,
    )


def compute_sprint_metrics(sprint_data):
    """Compute health score, ML prediction, burndown series, and actionable suggestions."""
    duration = max(1, _safe_int(sprint_data.get("duration"), 14))
    current_day = max(0, min(duration, _safe_int(sprint_data.get("current_day"), 7)))

    completed = max(0, _safe_int(sprint_data.get("completed_stories"), 0))
    in_progress = max(0, _safe_int(sprint_data.get("in_progress"), 0))
    todo = max(0, _safe_int(sprint_data.get("todo"), 0))

    team_size = max(1, _safe_int(sprint_data.get("team_size"), 5))
    blocked_tasks = max(0, _safe_int(sprint_data.get("blocked_tasks"), 0))
    story_points = max(0, _safe_int(sprint_data.get("story_points"), max(completed + in_progress + todo, 1) * 3))

    high_bugs = max(0, _safe_int(sprint_data.get("high_bugs"), 0))
    medium_bugs = max(0, _safe_int(sprint_data.get("medium_bugs"), 0))
    low_bugs = max(0, _safe_int(sprint_data.get("low_bugs"), 0))
    bugs = high_bugs + medium_bugs + low_bugs

    velocity = round(story_points / duration, 2) if duration > 0 else 0.0
    progress = min(100, round((current_day / duration) * 100))

    score = 100
    score -= bugs * 8
    score -= blocked_tasks * 5
    score -= max(0, duration - current_day) * 3
    if team_size < 3:
        score -= 5
    score = max(0, min(100, score))

    total_stories = completed + in_progress + todo
    bug_ratio = round(bugs / total_stories, 2) if total_stories > 0 else 0.0
    completion_rate = round(completed / total_stories, 2) if total_stories > 0 else 0.0

    status = "healthy" if score > 80 else ("warning" if score > 50 else "danger")

    predicted_score = max(0, min(100, score - (bug_ratio * 10) + (completion_rate * 5)))
    predicted_status = (
        "Success" if predicted_score > 75 else ("At Risk" if predicted_score > 40 else "Fail")
    )

    # RandomForest ML inference matching data/sprint.csv schema
    ml_label = None
    ml_confidence = None
    try:
        features = pd.DataFrame(
            [
                {
                    "planned_days": duration,
                    "current_day": current_day,
                    "total_bugs": bugs,
                    "high_bugs": high_bugs,
                    "medium_bugs": medium_bugs,
                    "low_bugs": low_bugs,
                    "total_stories": max(total_stories, 1),
                    "completed_stories": completed,
                    "in_progress": in_progress,
                    "todo": todo,
                }
            ]
        )
        pred = int(model.predict(features)[0])
        ml_label = "Healthy (Success)" if pred == 1 else "Collapse Risk"
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features)[0]
            ml_confidence = round(float(max(probs)) * 100, 1)
    except Exception as exc:
        app.logger.warning(f"ML inference skipped: {exc}")

    # Burndown curve (Ideal vs Actual/Projected remaining stories)
    days_labels = [f"Day {d}" for d in range(0, duration + 1)]
    base_total = max(total_stories, 1)
    ideal_burndown = [round(base_total * (1 - d / duration), 1) for d in range(0, duration + 1)]

    remaining_now = max(0, total_stories - completed)
    actual_burndown = []
    for d in range(0, duration + 1):
        if current_day == 0:
            actual_burndown.append(base_total if d == 0 else None)
        elif d <= current_day:
            val = base_total - ((base_total - remaining_now) * (d / current_day))
            actual_burndown.append(round(val, 1))
        else:
            actual_burndown.append(None)

    # Projected remaining line from current_day to duration
    projected_burndown = [None] * (duration + 1)
    if current_day > 0 and current_day < duration:
        burn_per_day = completed / current_day
        for d in range(current_day, duration + 1):
            proj = max(0.0, remaining_now - burn_per_day * (d - current_day))
            projected_burndown[d] = round(proj, 1)

    suggestions = []
    if high_bugs >= 3 or bug_ratio > 0.3:
        suggestions.append(
            "High Bug Ratio: Pause new feature pickup and prioritize resolving high-severity defects immediately."
        )
    if blocked_tasks > 0:
        suggestions.append(
            f"Blockers Detected: Scrum Master should escalate and clear {blocked_tasks} blocked item(s) today."
        )
    if velocity < 2 and duration > 5:
        suggestions.append(
            "Low Velocity: Story point burn rate is below target. Consider descoping low-priority To-Do items."
        )
    if (todo > completed + in_progress) and (current_day / duration) > 0.5:
        suggestions.append(
            "Schedule Slippage Risk: Over half the sprint has elapsed with most work still in To-Do."
        )
    if team_size < 3:
        suggestions.append(
            "Small Team Capacity: Low team headcount reduces resilience against unplanned bugs or absences."
        )
    if not suggestions:
        suggestions.append("On Track: Sprint velocity, bug load, and completion trajectory look healthy.")

    return {
        "duration": duration,
        "current_day": current_day,
        "completed": completed,
        "in_progress": in_progress,
        "todo": todo,
        "total_stories": total_stories,
        "team_size": team_size,
        "blocked_tasks": blocked_tasks,
        "story_points": story_points,
        "velocity": velocity,
        "bugs": bugs,
        "high_bugs": high_bugs,
        "medium_bugs": medium_bugs,
        "low_bugs": low_bugs,
        "bug_ratio": bug_ratio,
        "completion_rate": round(completion_rate * 100, 1),
        "progress": progress,
        "score": int(score),
        "predicted_score": int(predicted_score),
        "status": status,
        "predicted_status": predicted_status,
        "ml_label": ml_label,
        "ml_confidence": ml_confidence,
        "suggestions": suggestions,
        "chart_data": [completed, in_progress, todo],
        "bug_data": [high_bugs, medium_bugs, low_bugs],
        "burndown": {
            "labels": days_labels,
            "ideal": ideal_burndown,
            "actual": actual_burndown,
            "projected": projected_burndown,
        },
    }


def get_model_accuracy():
    csv_path = os.path.join(BASE_DIR, "data", "sprint.csv")
    if not os.path.exists(csv_path):
        return None, 0
    data = pd.read_csv(csv_path)
    total_sprints = len(data)
    if "outcome" in data.columns and total_sprints > 0:
        try:
            X = data.drop("outcome", axis=1)
            y = data["outcome"]
            y_pred = model.predict(X)
            return round(accuracy_score(y, y_pred) * 100, 1), total_sprints
        except Exception:
            return None, total_sprints
    return None, total_sprints


def extract_sprint_number(sprint_name):
    match = re.search(r"\d+", str(sprint_name))
    return int(match.group()) if match else 0


# === ROUTES === #


@app.route("/")
def index():
    if "user" in session:
        return redirect(url_for("dashboard"))
    return render_template("login.html")


@app.route("/login", methods=["POST"])
def login():
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "").strip()

    if not username or not password:
        return render_template("login.html", error="Username and password cannot be empty.")

    session["user"] = username
    return redirect(url_for("dashboard"))


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("index"))


@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("index"))

    accuracy, total_sprints = get_model_accuracy()
    all_sprints = session.get("all_sprints", [])

    if not all_sprints:
        return render_template(
            "dashboard.html",
            has_data=False,
            accuracy=accuracy,
            total_sprints=total_sprints,
            chart_data=[0, 0, 0],
            bug_data=[0, 0, 0],
            all_sprints=[],
            selected_idx=0,
        )

    requested_idx = request.args.get("sprint_idx")
    if requested_idx is not None:
        idx = max(0, min(len(all_sprints) - 1, _safe_int(requested_idx, len(all_sprints) - 1)))
    else:
        idx = len(all_sprints) - 1

    sprint_data = all_sprints[idx]
    metrics = compute_sprint_metrics(sprint_data)

    sprint_summaries = []
    for i, sp in enumerate(all_sprints):
        m = compute_sprint_metrics(sp)
        sprint_summaries.append(
            {
                "idx": i,
                "project_name": sp.get("project_name", "Project"),
                "sprint_name": sp.get("sprint_name", f"Sprint {i + 1}"),
                "day_progress": f"Day {m['current_day']}/{m['duration']}",
                "score": m["score"],
                "status": m["status"],
                "predicted_status": m["predicted_status"],
                "completion_rate": m["completion_rate"],
                "bugs": m["bugs"],
                "velocity": m["velocity"],
                "has_raw_issues": bool(sp.get("raw_issues")),
            }
        )

    return render_template(
        "dashboard.html",
        has_data=True,
        selected_idx=idx,
        sprint_summaries=sprint_summaries,
        progress=metrics["progress"],
        bugs=metrics["bugs"],
        high_bugs=metrics["high_bugs"],
        status=metrics["status"],
        day_progress=f"Day {metrics['current_day']}/{metrics['duration']}",
        score_num=metrics["score"],
        score=f"{metrics['score']}/100",
        predicted_score=f"{metrics['predicted_score']}/100",
        predicted_score_num=metrics["predicted_score"],
        predicted_status=metrics["predicted_status"],
        ml_label=metrics["ml_label"],
        ml_confidence=metrics["ml_confidence"],
        suggestions=metrics["suggestions"],
        accuracy=accuracy,
        total_sprints=total_sprints,
        chart_data=metrics["chart_data"],
        bug_data=metrics["bug_data"],
        burndown=metrics["burndown"],
        all_sprints=all_sprints,
        team_size=metrics["team_size"],
        blocked_tasks=metrics["blocked_tasks"],
        story_points=metrics["story_points"],
        velocity=metrics["velocity"],
        completion_rate=metrics["completion_rate"],
        total_stories=metrics["total_stories"],
        completed_stories=metrics["completed"],
        in_progress=metrics["in_progress"],
        todo=metrics["todo"],
        duration=metrics["duration"],
        current_day=metrics["current_day"],
        has_raw_issues=bool(sprint_data.get("raw_issues")),
        project_name=sprint_data.get("project_name", "SprintGuard Project"),
        sprint_name=sprint_data.get("sprint_name", f"Sprint {idx + 1}"),
        sprint_goal=sprint_data.get("sprint_goal", ""),
    )


@app.route("/api/simulate", methods=["POST"])
def api_simulate():
    """Real-time What-If Risk Simulator endpoint."""
    payload = request.get_json(silent=True) or {}
    metrics = compute_sprint_metrics(payload)
    return jsonify(
        {
            "score": metrics["score"],
            "predicted_score": metrics["predicted_score"],
            "status": metrics["status"],
            "predicted_status": metrics["predicted_status"],
            "ml_label": metrics["ml_label"],
            "ml_confidence": metrics["ml_confidence"],
            "suggestions": metrics["suggestions"],
            "completion_rate": metrics["completion_rate"],
        }
    )


@app.route("/load-demo")
def load_demo():
    """Populate realistic sample sprints so users can explore the dashboard immediately."""
    if "user" not in session:
        return redirect(url_for("index"))

    session["all_sprints"] = [
        {
            "project_name": "NovaPay Checkout",
            "sprint_name": "Sprint 11 - Payment Gateway",
            "sprint_goal": "Ship 3DS2 card authentication and reduce checkout latency below 250ms.",
            "duration": 14,
            "current_day": 12,
            "total_stories": 20,
            "completed_stories": 17,
            "in_progress": 2,
            "todo": 1,
            "team_size": 6,
            "blocked_tasks": 0,
            "story_points": 52,
            "high_bugs": 0,
            "medium_bugs": 1,
            "low_bugs": 1,
        },
        {
            "project_name": "NovaPay Checkout",
            "sprint_name": "Sprint 12 - Ledger Sync",
            "sprint_goal": "Migrate settlement webhooks to async workers and stabilize reconciliation.",
            "duration": 14,
            "current_day": 9,
            "total_stories": 22,
            "completed_stories": 10,
            "in_progress": 5,
            "todo": 7,
            "team_size": 5,
            "blocked_tasks": 2,
            "story_points": 44,
            "high_bugs": 2,
            "medium_bugs": 2,
            "low_bugs": 1,
        },
    ]
    session.modified = True
    return redirect(url_for("dashboard"))


@app.route("/export-report")
def export_report():
    """Download the currently selected sprint health report as CSV."""
    if "user" not in session:
        return redirect(url_for("index"))

    all_sprints = session.get("all_sprints", [])
    if not all_sprints:
        return redirect(url_for("dashboard"))

    idx = max(0, min(len(all_sprints) - 1, _safe_int(request.args.get("sprint_idx"), len(all_sprints) - 1)))
    sp = all_sprints[idx]
    m = compute_sprint_metrics(sp)

    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(["Field", "Value"])
    writer.writerow(["Project", sp.get("project_name", "Unknown")])
    writer.writerow(["Sprint", sp.get("sprint_name", f"Sprint {idx + 1}")])
    writer.writerow(["Goal", sp.get("sprint_goal", "")])
    writer.writerow(["Timeline", f"Day {m['current_day']}/{m['duration']}"])
    writer.writerow(["Health Score", f"{m['score']}/100"])
    writer.writerow(["Predicted Score", f"{m['predicted_score']}/100"])
    writer.writerow(["Predicted Outcome", m["predicted_status"]])
    writer.writerow(["ML Model Prediction", f"{m['ml_label']} ({m['ml_confidence']}%)"])
    writer.writerow(["Completion Rate", f"{m['completion_rate']}%"])
    writer.writerow(["Velocity (pts/day)", m["velocity"]])
    writer.writerow(["Stories (Done / In Progress / To-Do)", f"{m['completed']} / {m['in_progress']} / {m['todo']}"])
    writer.writerow(["Bugs (High / Medium / Low)", f"{m['high_bugs']} / {m['medium_bugs']} / {m['low_bugs']}"])
    writer.writerow(["Blocked Tasks", m["blocked_tasks"]])
    writer.writerow(["Recommendations", " | ".join(m["suggestions"])])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=sprint_health_report_{idx + 1}.csv"},
    )


@app.route("/input", methods=["GET", "POST"])
def input_data():
    if "user" not in session:
        return redirect(url_for("index"))

    if request.method == "POST":
        sprint_data = request.form.to_dict()

        total_stories = _safe_int(sprint_data.get("total_stories"), 0)
        completed_stories = _safe_int(sprint_data.get("completed_stories"), 0)
        in_progress = _safe_int(sprint_data.get("in_progress"), 0)
        todo = _safe_int(sprint_data.get("todo"), 0)

        if request.form.get("story_done") == "yes":
            completed_stories = total_stories
            in_progress = 0
            todo = 0

        sprint_data["completed_stories"] = completed_stories
        sprint_data["in_progress"] = in_progress
        sprint_data["todo"] = todo

        all_sprints = session.get("all_sprints", [])
        all_sprints.append(sprint_data)
        session["all_sprints"] = all_sprints
        session.modified = True

        return redirect(url_for("dashboard"))

    return render_template("input.html", default_repo=DEFAULT_REPO)


@app.route("/delete-sprint/<int:idx>", methods=["POST"])
def delete_sprint(idx):
    if "user" not in session:
        return redirect(url_for("index"))

    all_sprints = session.get("all_sprints", [])
    if 0 <= idx < len(all_sprints):
        all_sprints.pop(idx)
        session["all_sprints"] = all_sprints
        session.modified = True
    return redirect(url_for("dashboard"))


@app.route("/clear-data")
def clear_data():
    session.pop("all_sprints", None)
    session.pop("sprint_data", None)
    return redirect(url_for("dashboard"))


@app.route("/real-project")
def real_project():
    try:
        df = pd.read_csv(os.path.join(BASE_DIR, "data", "sprint_dataset.csv"))
        sprints = df.to_dict(orient="records")
        sprints = sorted(sprints, key=lambda x: extract_sprint_number(x.get("milestone", "")))
    except Exception:
        sprints = []

    try:
        with open(os.path.join(BASE_DIR, "data", "project_meta.json"), "r") as f:
            meta = json.load(f)
    except FileNotFoundError:
        meta = {"project_name": "Apache Airflow Project", "repo": "apache/airflow"}

    # Compute summary stats for the real project overview
    total = len(sprints)
    success_count = sum(1 for s in sprints if s.get("actual_result") == "Success")
    avg_completion = round(
        (sum(float(s.get("completion_rate", 0)) for s in sprints) / total) * 100, 1
    ) if total else 0

    matches = 0
    for s in sprints:
        sc = 100 - (s.get("bugs", 0) * 5)
        cr = s.get("completion_rate", 0)
        if cr < 0.8:
            sc -= 35
        pred = "Success" if sc >= 70 else "Failed"
        if pred == s.get("actual_result"):
            matches += 1
    model_match_rate = round((matches / total) * 100, 1) if total else 0

    return render_template(
        "real_project.html",
        sprints=sprints,
        meta=meta,
        summary={
            "total": total,
            "success_count": success_count,
            "success_rate": round((success_count / total) * 100, 1) if total else 0,
            "avg_completion": avg_completion,
            "model_match_rate": model_match_rate,
        },
    )


@app.route("/analyze/<int:id>")
def analyze(id):
    try:
        df = pd.read_csv(os.path.join(BASE_DIR, "data", "sprint_dataset.csv"))
        sprints = df.to_dict(orient="records")
        sprints = sorted(sprints, key=lambda x: extract_sprint_number(x.get("milestone", "")))
        sprint = sprints[id]

        score = 100
        score -= sprint["bugs"] * 5
        completion_rate = sprint["completed"] / max(1, sprint["total_stories"])

        if completion_rate < 0.8:
            score -= 35

        score = max(0, min(100, score))
        prediction = "Success" if score >= 70 else "Failed"

        suggestions = []
        if sprint["bugs"] > 5:
            suggestions.append("Reduce bug backlog before taking on additional stories.")
        if completion_rate < 0.8:
            suggestions.append("Improve sprint scoping and break down oversized tasks.")
        if sprint["total_stories"] > 30:
            suggestions.append("Lower WIP limits and workload per sprint.")

        return jsonify(
            {
                "milestone": sprint.get("milestone"),
                "score": int(score),
                "completion_rate": round(completion_rate * 100, 1),
                "prediction": prediction,
                "actual": sprint["actual_result"],
                "suggestions": suggestions,
            }
        )
    except Exception as e:
        app.logger.error(f"Failed to analyze sprint: {str(e)}")
        return jsonify({"error": str(e)}), 500


@app.route("/github_data", methods=["GET", "POST"])
def github_data():
    if "user" not in session:
        return redirect(url_for("index"))

    repo = request.values.get("repo", DEFAULT_REPO).strip() or DEFAULT_REPO
    try:
        (
            total_stories,
            completed,
            in_progress,
            todo,
            high_bugs,
            medium_bugs,
            low_bugs,
            blocked_tasks,
            raw_issues_list,
        ) = get_github_data(repo)

        sprint_data = {
            "project_name": repo,
            "sprint_name": "Live GitHub Sync",
            "sprint_goal": f"Synced {total_stories} issues directly from GitHub repository {repo}.",
            "total_stories": total_stories,
            "completed_stories": completed,
            "in_progress": in_progress,
            "todo": todo,
            "high_bugs": high_bugs,
            "medium_bugs": medium_bugs,
            "low_bugs": low_bugs,
            "blocked_tasks": blocked_tasks,
            "team_size": 5,
            "story_points": max(total_stories * 3, 1),
            "duration": 14,
            "current_day": 7,
            "raw_issues": raw_issues_list,
        }

        all_sprints = session.get("all_sprints", [])
        all_sprints.append(sprint_data)
        session["all_sprints"] = all_sprints
        session.modified = True

        return redirect(url_for("dashboard"))
    except Exception as e:
        app.logger.error(f"Error fetching GitHub data from {repo}: {e}")
        return render_template(
            "input.html",
            default_repo=repo,
            github_error=f"Could not sync GitHub repo '{repo}': {e}",
        )


@app.route("/view_real_sprint_data")
def view_real_sprint_data():
    if "user" not in session:
        return redirect(url_for("index"))

    all_sprints = session.get("all_sprints", [])
    if not all_sprints:
        return redirect(url_for("dashboard"))

    idx = max(0, min(len(all_sprints) - 1, _safe_int(request.args.get("sprint_idx"), len(all_sprints) - 1)))
    latest_sprint = all_sprints[idx]
    raw_issues = latest_sprint.get("raw_issues", [])
    metrics = compute_sprint_metrics(latest_sprint)

    return render_template(
        "real_sprint_data.html",
        issues=raw_issues,
        predicted_status=metrics["predicted_status"],
        repo_name=latest_sprint.get("project_name", DEFAULT_REPO),
    )


if __name__ == "__main__":
    app.run(debug=True, port=5001)

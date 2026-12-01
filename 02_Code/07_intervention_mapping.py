"""
07_intervention_mapping.py  (Thesis plan step 6: Intervention Mapping, RQ5 / O5)
-------------------------------------------------------------------------------
Input : 04_Results/tables/T06_profile_means.csv     (phenotype pattern)
        04_Results/tables/T07_profile_comparison.csv
        04_Results/tables/T15_profile_top_drivers.csv (profile-level SHAP drivers)
Output: 04_Results/tables/T16_intervention_matrix.csv
        04_Results/tables/T16b_change_objectives_long.csv
        04_Results/intervention_matrix.md  (readable version for the thesis)

Intervention Mapping (Bartholomew Eldredge / Fernandez et al., 2019) steps 1-3:
  Step 1 needs assessment   -> phenotype pattern + distress + top SHAP drivers
  Step 2 change objectives  -> performance objective x determinant per driver
  Step 3 methods            -> theory-based change methods (Kok et al., 2016)
                               with practical applications
Evidence references use the numbering of the literature review matrix
(06_Documentation/literature_review_matrix.xlsx).

The mapping is rule-based and transparent: the dictionaries below ARE the
mapping logic and can be edited by the researcher / experts.
This is a PROPOSAL (IM steps 1-3); no intervention is tested.
"""
import numpy as np
import pandas as pd

import config as C
from utils import StepLogger, save_table

L = StepLogger("07_intervention_mapping")

pm = pd.read_csv(C.TAB_DIR / "T06_profile_means.csv")
cmp_ = pd.read_csv(C.TAB_DIR / "T07_profile_comparison.csv").set_index("variable")
drv = pd.read_csv(C.TAB_DIR / "T15_profile_top_drivers.csv")

# ----------------------------------------------------------------------------
# Knowledge base: driver -> change objective, determinant, method, application
# ----------------------------------------------------------------------------
KB = {
    "pss_helplessness": dict(
        objective="Use a planned stress-coping response instead of Facebook when feeling overwhelmed",
        determinant="Skills; self-efficacy for coping",
        method="Planning coping responses; guided practice (Kok 2016)",
        application="4-session stress-management / problem-solving group run by the college counselling unit before exams",
        evidence="#23, #25, #26"),
    "gad7_total": dict(
        objective="Recognise anxiety cues and use a brief offline calming routine",
        determinant="Awareness; skills",
        method="Consciousness raising; skill training with guided practice",
        application="Brief CBT-based anxiety module; referral pathway when GAD-7 >= 10",
        evidence="#19, #25"),
    "phq9_total": dict(
        objective="Seek help for low mood and schedule rewarding offline activities",
        determinant="Attitude towards help-seeking; self-efficacy",
        method="Behavioural activation via goal setting and reinforcement; modelling of help-seeking",
        application="PHQ-9 screening in student health check with referral (PHQ-9 >= 10); behavioural-activation sessions",
        evidence="#6, #11, #23"),
    "reason_overcome_loneliness": dict(
        objective="Meet social-connection needs offline (peers, clubs) rather than through Facebook",
        determinant="Social support; outcome expectations",
        method="Mobilising social support; enhancing network linkages",
        application="Hostel peer-mentor / buddy groups and structured club activities for new and isolated students",
        evidence="#27, #25"),
    "psqi_global": dict(
        objective="Keep a regular sleep schedule and no Facebook in bed",
        determinant="Habit; self-regulation",
        method="Stimulus control (cue altering); implementation intentions ('If it is 11 pm, then phone goes on the desk')",
        application="Sleep-hygiene workshop + phone-free-bed challenge with self-monitoring",
        evidence="#28, #29, #25"),
    "bedtime_hours_after_9pm": dict(
        objective="Advance bedtime by stopping social media 60 min before sleep",
        determinant="Habit; perceived behavioural control",
        method="Implementation intentions; environmental restructuring (night-mode / app limits)",
        application="Automatic app limits after 23:00; bedtime reminders",
        evidence="#28, #29"),
    "sleep_hours": dict(
        objective="Protect at least 7 hours of sleep on study nights",
        determinant="Knowledge; habit",
        method="Self-monitoring of behaviour; goal setting",
        application="Sleep diary / wearable tracking with weekly feedback",
        evidence="#28, #25"),
    "peak_use_deep_night": dict(
        objective="Move social media use out of the deep-night hours",
        determinant="Habit; self-regulation",
        method="Stimulus control; implementation intentions",
        application="Scheduled 'Do not disturb' + phone outside bedroom",
        evidence="#28, #29"),
    "daily_internet_hours": dict(
        objective="Keep daily recreational use within a self-set limit",
        determinant="Self-regulation; awareness of actual use",
        method="Goal setting; self-monitoring with feedback",
        application="Screen-time tracker with a weekly 20% reduction goal (Brailovskaia-style reduction)",
        evidence="#28, #29, #30"),
    "peak_use_all_day": dict(
        objective="Bundle social media use into planned time windows instead of all-day checking",
        determinant="Habit; perceived behavioural control",
        method="Stimulus control; scheduled checking (time-boxing)",
        application="Notifications off; 3 fixed check-in windows per day",
        evidence="#29, #25"),
    "log_fb_friends": dict(
        objective="Curate the online network to reduce social comparison and constant updates",
        determinant="Outcome expectations; habit",
        method="Consciousness raising; environmental restructuring (mute / unfollow)",
        application="'Digital declutter' session: mute non-essential contacts and groups",
        evidence="#14, #25"),
    "log_followers": dict(
        objective="Reduce reward-seeking from audience size and reactions",
        determinant="Outcome expectations",
        method="Re-attribution; consciousness raising about variable rewards",
        application="Psycho-education on reward loops; hide like-counts where possible",
        evidence="#14, #25"),
    "log_reactions_per_day": dict(
        objective="Stop checking for reactions after posting",
        determinant="Habit; outcome expectations",
        method="Cue altering; self-monitoring",
        application="Turn off reaction notifications; delayed-checking rule",
        evidence="#14, #29"),
    "log_posts_per_day": dict(
        objective="Post less frequently and more intentionally",
        determinant="Habit; self-regulation",
        method="Goal setting; self-monitoring",
        application="Posting diary with weekly limit",
        evidence="#25, #29"),
    "n_social_accounts": dict(
        objective="Consolidate and reduce the number of active accounts",
        determinant="Perceived behavioural control",
        method="Environmental restructuring; goal setting",
        application="Account audit: deactivate unused / duplicate accounts",
        evidence="#25"),
    "has_fake_id": dict(
        objective="Deactivate fake / secondary identities",
        determinant="Attitude; social norms",
        method="Consciousness raising; shifting perspective",
        application="Discussion module on online identity and privacy",
        evidence="#25"),
    "internet_spend_bdt_month": dict(
        objective="Set and keep a monthly data budget",
        determinant="Self-regulation",
        method="Self-monitoring; goal setting",
        application="Data-budget tracking on the phone",
        evidence="#25"),
}
DEFAULT_KB = dict(objective="Reduce the influence of this factor on use",
                  determinant="Awareness", method="Consciousness raising",
                  application="Psycho-education", evidence="#25, #26")

# Component-pattern specific methods (from the phenotype itself) --------------
COMPONENT_KB = {
    "SA": ("Salience: reduce preoccupation and thinking about Facebook",
           "Attention re-focusing; stimulus control (remove app from home screen)", "#25, #29"),
    "TOL": ("Tolerance: stop escalation of use time",
            "Goal setting with graded reduction; self-monitoring", "#28, #29"),
    "MOOD": ("Mood modification: replace Facebook as an emotion-regulation tool",
             "Planning coping responses; stress management; behavioural activation", "#23, #25"),
    "RELA": ("Relapse: keep reduction goals after slips",
             "Implementation intentions; relapse-prevention coping plans", "#25, #29"),
    "WIT": ("Withdrawal: tolerate not being online",
            "Graded exposure to offline periods; coping with urges (urge surfing)", "#25, #30"),
    "CON": ("Conflict: protect study time and relationships",
            "Environmental restructuring (app blockers during study); contracting with peers", "#25, #28"),
}

short = ["SA", "TOL", "MOOD", "RELA", "WIT", "CON"]
NICE = {"phq9_total": "PHQ-9", "gad7_total": "GAD-7", "pss_helplessness": "PSS-helplessness",
        "psqi_global": "PSQI"}


def level_of_prevention(row) -> str:
    pos = float(str(cmp_.loc["label_polythetic", f"P{int(row.profile_id)}"]).rstrip("%"))
    mean_z = np.mean([row[f"{s}_z"] for s in short])
    if pos >= 80 or mean_z > 1.0:
        return "Indicated (targeted counselling) + clinical screening/referral"
    if pos >= 40:
        return "Selective / indicated (group programme)"
    if pos >= 5:
        return "Selective (brief self-help + monitoring)"
    return "Universal (awareness / digital-wellbeing literacy)"


matrix, longrows = [], []
for _, r in pm.iterrows():
    pid = int(r.profile_id)
    elevated = [s for s in short if r[f"{s}_z"] >= 0.5]
    comp_txt = "; ".join(f"{s} z={r[f'{s}_z']:+.2f}" for s in short)
    dist = {v: cmp_.loc[v, f"P{pid}"] for v in ["phq9_total", "gad7_total", "pss_helplessness", "psqi_global"]}
    pos = cmp_.loc["label_polythetic", f"P{pid}"]
    d = drv[(drv.profile_id == pid) & (~drv.feature.str.startswith("("))]
    drivers = d.feature.tolist()

    objectives, methods, apps, evid = [], [], [], set()
    for s in elevated:
        o, mth, ev = COMPONENT_KB[s]
        objectives.append(o)
        methods.append(mth)
        evid.update(x.strip() for x in ev.split(","))
        longrows.append({"profile_id": pid, "profile_name": r.profile_name, "source": f"BFAS component {s}",
                         "performance_objective": o, "determinant": "Self-regulation",
                         "change_method": mth, "practical_application": "", "evidence": ev})
    for f in drivers:
        kb = KB.get(f, DEFAULT_KB)
        objectives.append(kb["objective"])
        methods.append(kb["method"])
        apps.append(kb["application"])
        evid.update(x.strip() for x in kb["evidence"].split(","))
        longrows.append({"profile_id": pid, "profile_name": r.profile_name, "source": f"SHAP driver: {f}",
                         "performance_objective": kb["objective"], "determinant": kb["determinant"],
                         "change_method": kb["method"], "practical_application": kb["application"],
                         "evidence": kb["evidence"]})
    if not elevated and not drivers:
        objectives.append("Maintain balanced use; recognise early warning signs")
        methods.append("Consciousness raising; self-monitoring (light-touch)")
        apps.append("Orientation-week digital-wellbeing talk; self-check quiz")
        evid.update(["#25", "#30"])
        longrows.append({"profile_id": pid, "profile_name": r.profile_name, "source": "low-risk profile",
                         "performance_objective": objectives[-1], "determinant": "Knowledge; awareness",
                         "change_method": methods[-1], "practical_application": apps[-1],
                         "evidence": "#25, #30"})

    matrix.append({
        "profile_id": pid, "profile_name": r.profile_name, "n": int(r.n), "share_pct": r.share_pct,
        "IM1_needs_bfas_pattern": comp_txt,
        "IM1_elevated_components": ", ".join(elevated) if elevated else "none",
        "IM1_pct_problematic_polythetic": pos,
        "IM1_distress_PHQ9_GAD7_PSShelp_PSQI": " | ".join(f"{NICE[k]} {v}" for k, v in dist.items()),
        "IM1_top_modifiable_SHAP_drivers": ", ".join(drivers) if drivers else "none elevated",
        "IM2_performance_objectives": " || ".join(dict.fromkeys(objectives)),
        "IM3_change_methods": " || ".join(dict.fromkeys(methods)),
        "IM3_practical_applications": " || ".join(dict.fromkeys(apps)) if apps else "see methods",
        "prevention_level": level_of_prevention(r),
        "evidence_refs": ", ".join(sorted(evid, key=lambda x: int(x.strip("#")))),
    })

mat = pd.DataFrame(matrix)
save_table(mat, "T16_intervention_matrix")
save_table(pd.DataFrame(longrows), "T16b_change_objectives_long")

# Markdown version ------------------------------------------------------------
lines = ["# Phenotype x intervention matrix (Intervention Mapping steps 1-3)", "",
         "Generated by `02_Code/07_intervention_mapping.py` from the phenotype (step 3) and",
         "profile-level SHAP (step 5) results. Evidence numbers refer to the literature review matrix.",
         "This is a proposed, untested intervention plan.", ""]
for _, m in mat.iterrows():
    lines += [f"## P{m.profile_id}: {m.profile_name} (n = {m.n}, {m.share_pct}%)", "",
              f"- **Prevention level:** {m.prevention_level}",
              f"- **BFAS pattern (z):** {m.IM1_needs_bfas_pattern}",
              f"- **Problematic use (polythetic):** {m.IM1_pct_problematic_polythetic}",
              f"- **Distress, mean (SD):** {m['IM1_distress_PHQ9_GAD7_PSShelp_PSQI']}",
              f"- **Key modifiable SHAP drivers:** {m.IM1_top_modifiable_SHAP_drivers}", "",
              "**Performance objectives (IM step 2)**", ""]
    lines += [f"- {o}" for o in m.IM2_performance_objectives.split(" || ")]
    lines += ["", "**Change methods (IM step 3, Kok et al. 2016 taxonomy)**", ""]
    lines += [f"- {o}" for o in m.IM3_change_methods.split(" || ")]
    lines += ["", "**Practical applications**", ""]
    lines += [f"- {o}" for o in m.IM3_practical_applications.split(" || ")]
    lines += ["", f"Evidence: {m.evidence_refs}", ""]
(C.RES_DIR / "intervention_matrix.md").write_text("\n".join(lines), encoding="utf-8")
L.log(mat[["profile_id", "profile_name", "IM1_elevated_components", "IM1_top_modifiable_SHAP_drivers",
           "prevention_level"]].to_string(index=False))
L.log("Step 7 finished.")

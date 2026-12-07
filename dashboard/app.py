"""AssembleGuide session dashboard. Run: python -m streamlit run dashboard/app.py"""

import csv
import io
import json
import os
from pathlib import Path
from statistics import mean
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = os.environ.get("ASSEMBLEGUIDE_API", "http://127.0.0.1:8000").rstrip("/")
VERDICT = {"ok": "정상", "error": "오류", "pending": "대기"}
ERROR = {
    "none": "없음",
    "block": "블록",
    "position": "위치",
    "rotation": "회전",
    "layer": "층",
    "skip": "건너뜀",
}


def get(path, base=BASE):
    try:
        with urlopen(base + path, timeout=5) as response:
            return json.load(response)
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
        raise RuntimeError(f"{path}: {exc}") from exc


def summarize(events):
    # API returns events in event_id order. Repeated events are retained;
    # current status is the latest recorded verdict for each distinct step.
    latest = {}
    for event in sorted(events, key=lambda r: r["event_id"]):
        latest[event["step"]] = event
    errors = [r for r in events if r.get("verdict") == "error"]
    latencies = [
        r["latency_s"]
        for r in events
        if r.get("state") == "judge"
        and r.get("verdict") in ("ok", "error")
        and r.get("latency_s") is not None
    ]
    return {
        "latest": latest,
        "ok": sum(r.get("verdict") == "ok" for r in latest.values()),
        "error": sum(r.get("verdict") == "error" for r in latest.values()),
        "pending": sum(r.get("verdict") == "pending" for r in latest.values()),
        "error_events": len(errors),
        "mean_latency": mean(latencies) if latencies else None,
        "error_counts": {
            k: sum(r.get("error_type") == k for r in errors) for k in ERROR if k != "none"
        },
    }


def total_steps(design_id):
    # Only read a matching local design JSON, never a path supplied by the API.
    for path in (ROOT / "designs").glob("*.json"):
        if path.stem == design_id:
            try:
                steps = json.loads(path.read_text(encoding="utf-8"))["steps"]
                return len(steps) if isinstance(steps, list) and steps else None
            except (OSError, ValueError, KeyError, TypeError):
                return None
    return None


def export_csv(events):
    fields = [
        "event_id",
        "received_at",
        "session_id",
        "method",
        "step",
        "t",
        "state",
        "hand_present",
        "pred_block",
        "pred_score",
        "pred_x_mm",
        "pred_y_mm",
        "pred_rot",
        "pred_layer",
        "verdict",
        "error_type",
        "latency_s",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(events)
    return buffer.getvalue().encode("utf-8-sig")


def main():
    import streamlit as st

    st.set_page_config(page_title="AssembleGuide", page_icon="🧱", layout="wide")
    st.title("AssembleGuide | 조립 대시보드")
    st.caption("FastAPI에 저장된 조립 세션 및 판정 이벤트 조회")
    st.sidebar.header("연결 설정")
    st.sidebar.code(BASE)
    st.sidebar.button("새로고침", use_container_width=True)
    try:
        health = get("/health")
        if health.get("status") != "ok":
            st.error("서버가 정상 상태를 반환하지 않았습니다.")
            return
        sessions = get("/sessions")
    except RuntimeError as exc:
        st.error("FastAPI 서버에 연결할 수 없습니다. 서버 창을 켜 둔 뒤 새로고침하세요.")
        st.caption(str(exc))
        return
    st.sidebar.success("FastAPI 연결 정상")
    if not sessions:
        st.info(
            "저장된 조립 세션이 없습니다. 서버 테스트 코드를 실행하거나 실제 조립을 시작하세요."
        )
        return
    by_id = {s["session_id"]: s for s in sessions}

    def session_label(sid):
        s = by_id[sid]
        return f"{s['design_id']} | {s['participant']} | {s['mode'].upper()} | {sid[:8]}"

    sid = st.sidebar.selectbox("조립 세션 선택", list(by_id), format_func=session_label)
    session = by_id[sid]
    if session.get("participant") == "DEMO_TEST":
        st.warning("현재 세션은 가상 테스트 데이터입니다. 실제 웹캠 판정 결과가 아닙니다.")
    st.subheader(f"설계 {session['design_id']} · 참가자 {session['participant']}")
    st.caption(
        f"방식: {'AR' if session['mode'] == 'ar' else '종이 설명서'} | 시작: {session['created_at']} | ID: {sid}"
    )
    try:
        events = get("/sessions/" + quote(sid, safe="") + "/steps")
    except RuntimeError as exc:
        st.error("조립 기록을 불러오지 못했습니다.")
        st.caption(str(exc))
        return
    method_options = list(dict.fromkeys(r["method"] for r in events))
    if len(method_options) > 1:
        method = st.sidebar.selectbox(
            "판정 방식",
            method_options,
            index=method_options.index("final") if "final" in method_options else 0,
        )
        events = [r for r in events if r["method"] == method]
    elif method_options:
        st.sidebar.caption("판정 방식: " + method_options[0])
    stats = summarize(events)
    total = total_steps(session["design_id"])
    a, b, c, d = st.columns(4)
    a.metric("정상 완료 단계", f"{stats['ok']} / {total}" if total else stats["ok"])
    b.metric("현재 오류 단계", stats["error"])
    c.metric("누적 오류 이벤트", stats["error_events"])
    d.metric(
        "평균 판정 지연",
        f"{stats['mean_latency']:.3f} s" if stats["mean_latency"] is not None else "—",
    )
    if total is not None:
        st.progress(min(stats["ok"] / total, 1.0))
    else:
        st.caption("설계 JSON을 찾을 수 없어 전체 단계 수는 표시하지 않습니다.")
    st.caption(
        "현재 상태는 단계별 마지막 이벤트 기준입니다. 누적 오류는 수정 전 기록도 포함합니다. 정답 라벨과 비교한 정확도는 아닙니다."
    )
    if not events:
        st.info("아직 기록된 판정 이벤트가 없습니다.")
        return
    st.subheader("단계별 현재 상태")
    st.dataframe(
        [
            {
                "단계": k,
                "인식 블록": r.get("pred_block"),
                "판정": VERDICT.get(r.get("verdict"), r.get("verdict")),
                "오류": ERROR.get(r.get("error_type"), r.get("error_type")),
                "영상 시각(초)": r.get("t"),
            }
            for k, r in sorted(stats["latest"].items())
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.subheader("오류 유형별 누적 이벤트")
    st.bar_chart(
        {
            "오류 유형": [ERROR[k] for k in stats["error_counts"]],
            "건수": list(stats["error_counts"].values()),
        },
        x="오류 유형",
        y="건수",
    )
    st.subheader("전체 판정 기록")
    st.dataframe(
        [
            {
                "이벤트": r["event_id"],
                "단계": r["step"],
                "인식 블록": r.get("pred_block"),
                "판정": VERDICT.get(r["verdict"], r["verdict"]),
                "오류": ERROR.get(r.get("error_type"), r.get("error_type")),
                "지연(초)": r.get("latency_s"),
                "저장 시각": r.get("received_at"),
            }
            for r in events
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "판정 기록 CSV 다운로드", export_csv(events), file_name=f"{sid}_steps.csv", mime="text/csv"
    )
    st.caption(
        "현재 화면은 기록 조회용이며 실시간 카메라 영상 및 AR 안내는 app.py 통합 이후 연결합니다."
    )


if __name__ == "__main__":
    main()

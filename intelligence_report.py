"""
Meeting Intelligence Report Generator — GPT-4o powered behavioral analysis.

Takes raw meeting data (speaker turns, utterances, reactions, behavioral signals,
interpersonal dynamics) and generates a genuine intelligence brief for the meeting owner.

Report sections:
1. Executive Summary — what happened, who was engaged, key outcomes
2. Speaker Analysis — who spoke most/least, speaking patterns
3. Reaction Intelligence — how each utterance landed, hidden disagreements
4. Power Dynamics — deference patterns, who challenged whom, validation seeking
5. Behavioral Flags — body language contradicting verbal agreement
6. Relationship Map — pairwise comfort/tension, rapport indicators
7. Recommendations — what to probe, who to follow up with, confidence assessment
8. Meeting Effectiveness Score — overall assessment

Designed for private consumption by the meeting organizer.
"""

import json
import os
import time
from typing import Optional, Dict, List, Any


async def generate_intelligence_report(
    utterances: list,
    meeting_data: dict,
    behavioral_report: Optional[dict] = None,
    session_duration: float = 0.0,
    participant_names: Optional[List[str]] = None,
    nlp_summary: Optional[Dict[str, Any]] = None,
) -> dict:
    """
    Generate a comprehensive meeting intelligence report using GPT-4o.
    
    Args:
        utterances: List of utterance objects with speaker_name, text, started_at, ended_at
        meeting_data: Dict from MeetingEngine.get_meeting_data_for_summary()
            - speaker_turns, key_moments, reactions, attention_scores
        behavioral_report: Dict from BehavioralEngine.get_meeting_psychology_report()
            - power_dynamics, hidden_disagreements, relationship_map, etc.
        session_duration: Total session duration in seconds
        participant_names: List of all participant names
    
    Returns:
        Dict with structured report sections + raw GPT-4o analysis
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return _generate_fallback_report(utterances, meeting_data, behavioral_report)

    # Build comprehensive context for GPT-4o
    context = _build_analysis_context(
        utterances, meeting_data, behavioral_report,
        session_duration, participant_names, nlp_summary
    )
    
    try:
        import openai
        client = openai.OpenAI(api_key=api_key)
        
        system_prompt = """You are an elite behavioral intelligence analyst specializing in meeting dynamics. 
You receive raw behavioral data from a computer vision system that tracks facial expressions, 
head movements, gaze patterns, and body language during meetings.

Your job is to produce a frank, actionable intelligence brief for the meeting organizer (Yuv). 
Be direct. Don't hedge excessively. When the data suggests something, say it clearly.

You understand:
- Lip compression = suppressing disagreement or discomfort
- Gaze aversion during specific topics = avoidance or discomfort with that subject
- Freeze response = processing threatening/unexpected information
- Mirroring = rapport and agreement
- Leaning forward = engagement and interest
- Asymmetric expressions = skepticism or masked emotions
- Post-speech gaze targets = seeking validation (looking at specific person after making a point)
- Blink rate increases while speaking = cognitive load or stress about what they're saying
- Eyebrow flash = recognition and agreement signal

When you see behavioral signals that contradict verbal agreement, flag them explicitly.
When someone shows discomfort at a specific moment, cross-reference with what was being said.

Format your report as structured JSON with these sections:
1. executive_summary (string, 2-3 paragraphs)
2. speaker_analysis (array of {name, speaking_time_pct, style_notes, engagement_they_generated})
3. reaction_intelligence (array of {utterance_summary, speaker, reactions: [{listener, behavioral_response, interpretation}]})
4. power_dynamics (object: {hierarchy_observed, deference_patterns: [], challenges: [], validation_seeking: []})
5. hidden_signals (array of {moment, people_involved, surface_behavior, underlying_signal, recommendation})
6. relationship_map (array of {person_a, person_b, rapport_level: 1-10, tension_level: 1-10, notes})
7. recommendations (array of {target_person, topic, action, rationale, confidence: "high"/"medium"/"low"})
8. meeting_effectiveness (object: {score: 1-100, engagement_quality, decision_clarity, participation_balance, key_concerns})
9. power_map — WHO held power at each stage of the meeting. Track shifts. Include: {stages: [{time_range, power_holder, evidence}]}
10. hidden_agenda_detection — Moments where body language suggested unstated concerns. {moments: [{timestamp, person, surface_behavior, likely_hidden_concern, evidence, confidence}]}
11. decision_confidence — For each decision or agreement reached, how confident was the room REALLY? {decisions: [{topic, stated_agreement_level, actual_confidence, skeptics, believers, evidence}]}
12. watch_list — Anyone who seemed evasive, stressed, or uncomfortable. {people: [{name, concern_level: 1-10, primary_signals, when_it_peaked, possible_reasons}]}
13. persuasion_opportunities — Who was on the fence and what might tip them. {targets: [{name, current_stance, persuadable: true/false, approach_suggestion, key_concern_to_address}]}

Return ONLY valid JSON. No markdown wrapping."""

        user_prompt = f"""Analyze this meeting and produce an intelligence brief.

MEETING DATA:
{context}

Generate the full structured intelligence report as JSON."""

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=4000,
            temperature=0.4,
            response_format={"type": "json_object"},
        )
        
        raw_response = response.choices[0].message.content
        try:
            report = json.loads(raw_response)
        except json.JSONDecodeError:
            report = {"raw_analysis": raw_response, "parse_error": True}
        
        report["_meta"] = {
            "generated_at": time.time(),
            "model": "gpt-4o",
            "session_duration_min": round(session_duration / 60, 1),
            "participant_count": len(participant_names) if participant_names else 0,
            "utterance_count": len(utterances),
            "tokens_used": response.usage.total_tokens if response.usage else 0,
        }
        
        return report
        
    except Exception as e:
        print(f"[Intelligence] GPT-4o report generation failed: {e}")
        report = _generate_fallback_report(utterances, meeting_data, behavioral_report)
        report["_error"] = str(e)
        return report


def _build_analysis_context(
    utterances: list,
    meeting_data: dict,
    behavioral_report: Optional[dict],
    session_duration: float,
    participant_names: Optional[List[str]],
    nlp_summary: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a comprehensive text context from all data sources."""
    sections = []
    
    # ── Meeting overview ──
    duration_min = session_duration / 60 if session_duration > 0 else 0
    sections.append(f"DURATION: {duration_min:.0f} minutes")
    if participant_names:
        sections.append(f"PARTICIPANTS: {', '.join(participant_names)}")
    
    # ── Transcript ──
    if utterances:
        sections.append("\n--- TRANSCRIPT ---")
        for u in utterances[-100:]:  # Last 100 utterances to stay within token limits
            ts = ""
            if hasattr(u, 'started_at') and u.started_at:
                ts = time.strftime("%H:%M:%S", time.localtime(u.started_at))
            elif isinstance(u, dict) and u.get('started_at'):
                try:
                    ts = time.strftime("%H:%M:%S", time.localtime(float(u['started_at'])))
                except (ValueError, TypeError):
                    ts = str(u['started_at'])[:8]
            
            speaker = getattr(u, 'speaker_name', None) or (u.get('speaker_name') if isinstance(u, dict) else 'Unknown')
            text = getattr(u, 'text', None) or (u.get('text') if isinstance(u, dict) else '')
            sections.append(f"[{ts}] {speaker}: {text}")
    
    # ── Speaker turns ──
    speaker_turns = meeting_data.get("speaker_turns", [])
    if speaker_turns:
        sections.append("\n--- SPEAKER TURNS ---")
        # Compute speaking time per person
        speaking_time = {}  # type: Dict[str, float]
        for turn in speaker_turns:
            name = turn.get("name", "Unknown")
            dur = turn.get("duration", 0)
            speaking_time[name] = speaking_time.get(name, 0) + dur
        
        total_speaking = sum(speaking_time.values()) or 1
        for name, dur in sorted(speaking_time.items(), key=lambda x: -x[1]):
            pct = (dur / total_speaking) * 100
            sections.append(f"  {name}: {dur:.0f}s ({pct:.0f}% of speaking time)")
    
    # ── Key moments ──
    key_moments = meeting_data.get("key_moments", [])
    if key_moments:
        sections.append("\n--- KEY BEHAVIORAL MOMENTS ---")
        for m in key_moments[-30:]:
            ts = ""
            if m.get("timestamp"):
                ts = time.strftime("%H:%M:%S", time.localtime(m["timestamp"]))
            sections.append(
                f"  [{ts}] {m.get('person_name', '?')}: "
                f"engagement {m.get('engagement_delta', 0):+.0f}pts, "
                f"emotion={m.get('emotion', '?')}. "
                f"Context: \"{m.get('utterance_text', '')[:100]}\""
            )
    
    # ── Reactions ──
    reactions = meeting_data.get("reactions", [])
    if reactions:
        sections.append("\n--- REACTIONS TO UTTERANCES ---")
        # Group by utterance
        by_utterance = {}  # type: Dict[str, List[dict]]
        for r in reactions[-100:]:
            ut = r.get("utterance_text", r.get("utterance_speaker", "?"))[:60]
            if ut not in by_utterance:
                by_utterance[ut] = []
            by_utterance[ut].append(r)
        
        for ut_key, rxns in list(by_utterance.items())[-20:]:
            sections.append(f"\n  During: \"{ut_key}...\"")
            for r in rxns:
                delta = r.get("engagement_delta", 0)
                direction = "▲" if delta > 0 else "▼" if delta < 0 else "→"
                sections.append(
                    f"    {r.get('person_name', '?')}: "
                    f"{direction} {abs(delta):.0f}pts "
                    f"(emotion: {r.get('emotion_before', '?')} → {r.get('emotion_after', '?')})"
                )
    
    # ── Attention scores ──
    attention = meeting_data.get("attention_scores", {})
    if attention:
        sections.append("\n--- ATTENTION TO SPEAKER ---")
        for pid, data in attention.items():
            sections.append(
                f"  {data.get('name', '?')}: "
                f"attention score {data.get('score', 0):.0f}/100"
                f"{' (SPEAKER)' if data.get('is_speaker') else ''}"
            )
    
    # ── Behavioral psychology report ──
    if behavioral_report:
        sections.append("\n--- BEHAVIORAL PSYCHOLOGY ANALYSIS ---")
        
        # Power dynamics
        power = behavioral_report.get("power_dynamics", {})
        if power:
            sections.append("\nPower Dynamics:")
            dom_ranking = power.get("dominance_ranking", [])
            if dom_ranking:
                sections.append(f"  Dominance ranking: {', '.join(str(d) for d in dom_ranking[:5])}")
            val_targets = power.get("validation_targets", {})
            if val_targets:
                for speaker_name, targets in val_targets.items():
                    if targets:
                        sections.append(f"  {speaker_name} seeks validation from: {', '.join(str(t) for t in targets[:3])}")
        
        # Gaze matrix
        gaze = behavioral_report.get("gaze_matrix", {})
        if gaze:
            sections.append("\nGaze Patterns (who looks at whom, % of time):")
            for observer, targets in gaze.items():
                if isinstance(targets, dict):
                    top_targets = sorted(targets.items(), key=lambda x: -x[1])[:3]
                    for target, pct in top_targets:
                        if pct > 10:
                            sections.append(f"  {observer} → {target}: {pct:.0f}%")
        
        # Hidden disagreements
        hidden = behavioral_report.get("hidden_disagreements", [])
        if hidden:
            sections.append("\nHidden Disagreements (body language contradicting verbal):")
            for h in hidden[:10]:
                sections.append(f"  {h}")
        
        # Relationship map
        relationships = behavioral_report.get("relationship_map", {})
        if relationships:
            sections.append("\nRelationship Indicators:")
            for pair_key, data in relationships.items():
                if isinstance(data, dict):
                    sections.append(
                        f"  {pair_key}: "
                        f"rapport={data.get('rapport', '?')}, "
                        f"tension={data.get('tension', '?')}"
                    )
        
        # Per-person behavioral state
        person_states = behavioral_report.get("person_states", {})
        if person_states:
            sections.append("\nPer-Person Behavioral State:")
            for name, state in person_states.items():
                flags = state.get("behavioral_flags", [])
                sections.append(
                    f"  {name}: "
                    f"discomfort={state.get('discomfort_score', 0):.0f}, "
                    f"agreement={state.get('agreement_score', 50):.0f}, "
                    f"confidence={state.get('confidence_score', 50):.0f}, "
                    f"stress={state.get('stress_score', 0):.0f}"
                    f"{(' | flags: ' + ', '.join(flags)) if flags else ''}"
                )

    # ── NLP Analysis ──
    if nlp_summary:
        sections.append("\n--- NLP ANALYSIS ---")

        avg_sent = nlp_summary.get("average_sentiment", 0)
        sections.append(f"\nOverall Sentiment: {avg_sent:.3f} compound")

        speaker_sent = nlp_summary.get("speaker_sentiment", {})
        if speaker_sent:
            sections.append("Per-Speaker Sentiment:")
            for speaker, score in speaker_sent.items():
                sections.append(f"  {speaker}: {score:.3f}")

        kw_counts = nlp_summary.get("keyword_category_counts", {})
        if kw_counts:
            sections.append(f"\nKeyword Detection: {json.dumps(kw_counts)}")

        speaker_kw = nlp_summary.get("speaker_keyword_profile", {})
        if speaker_kw:
            sections.append("Speaker Keyword Profiles:")
            for speaker, cats in speaker_kw.items():
                sections.append(f"  {speaker}: {json.dumps(cats)}")

        unanswered = nlp_summary.get("unanswered_questions", [])
        total_q = nlp_summary.get("total_questions", 0)
        answered_q = nlp_summary.get("answered_questions", 0)
        sections.append(f"\nQuestions: {total_q} total, {answered_q} answered, {len(unanswered)} unanswered")
        for q in unanswered[:10]:
            sections.append(f"  UNANSWERED [{q.get('speaker', '?')}]: {q.get('text', '')[:120]}")

        mismatches = nlp_summary.get("mismatch_alerts", [])
        if mismatches:
            sections.append(f"\nVerbal-Behavioral Mismatches ({len(mismatches)}):")
            for m in mismatches[:15]:
                sections.append(
                    f"  [{m.get('severity', '?')}] {m.get('person', '?')}: "
                    f"verbal={m.get('verbal_signal', '?')}, "
                    f"physical={m.get('physical_signal', '?')} "
                    f"({m.get('mismatch_type', '')})"
                )

        topics = nlp_summary.get("topic_segments", [])
        if topics:
            sections.append(f"\nTopic Segments ({len(topics)}):")
            for t in topics:
                label = t.get("summary_label", "?")
                count = t.get("utterance_count", 0)
                sections.append(f"  {label} ({count} utterances)")

    return "\n".join(sections)


def _generate_fallback_report(
    utterances: list,
    meeting_data: dict,
    behavioral_report: Optional[dict],
) -> dict:
    """Generate a basic report without GPT-4o (data-only, no interpretation)."""
    
    # Compute basic stats
    speaker_turns = meeting_data.get("speaker_turns", [])
    speaking_time = {}  # type: Dict[str, float]
    for turn in speaker_turns:
        name = turn.get("name", "Unknown")
        dur = turn.get("duration", 0)
        speaking_time[name] = speaking_time.get(name, 0) + dur
    
    key_moments = meeting_data.get("key_moments", [])
    reactions = meeting_data.get("reactions", [])
    
    # Find most/least engaged
    attention = meeting_data.get("attention_scores", {})
    
    return {
        "executive_summary": (
            f"Meeting with {len(speaking_time)} speakers. "
            f"{len(utterances)} utterances captured. "
            f"{len(key_moments)} key behavioral moments detected. "
            f"GPT-4o analysis unavailable — showing raw data only."
        ),
        "speaker_analysis": [
            {
                "name": name,
                "speaking_time_seconds": round(dur, 1),
                "speaking_time_pct": round((dur / max(sum(speaking_time.values()), 1)) * 100, 1),
            }
            for name, dur in sorted(speaking_time.items(), key=lambda x: -x[1])
        ],
        "key_moments_count": len(key_moments),
        "key_moments": key_moments[-20:],
        "reactions_count": len(reactions),
        "meeting_effectiveness": {
            "score": None,
            "note": "GPT-4o required for effectiveness scoring",
        },
        "_meta": {
            "generated_at": time.time(),
            "model": "fallback",
            "note": "Set OPENAI_API_KEY for full intelligence report",
        },
    }


async def generate_quick_insight(
    utterance_text: str,
    speaker_name: str,
    reactions: list,
    behavioral_context: Optional[dict] = None,
) -> Optional[str]:
    """
    Generate a quick real-time insight for a single utterance + reactions.
    Used for live meeting mode — shows insights as they happen.
    
    Returns a short natural language insight string, or None if not noteworthy.
    """
    # Only generate insight if there's a significant reaction
    significant_reactions = [r for r in reactions if abs(r.get("engagement_delta", 0)) >= 8]
    if not significant_reactions:
        return None
    
    # Build a concise insight without API call (fast path)
    insights = []
    for r in significant_reactions:
        name = r.get("person_name", "Someone")
        delta = r.get("engagement_delta", 0)
        emotion_after = r.get("emotion_after", "neutral")
        
        if delta < -10:
            if emotion_after == "confused":
                insights.append(f"{name} seemed confused ({delta:+.0f}pts)")
            elif emotion_after == "distracted":
                insights.append(f"{name} disengaged ({delta:+.0f}pts)")
            else:
                insights.append(f"{name} pulled back ({delta:+.0f}pts)")
        elif delta > 10:
            if emotion_after == "happy":
                insights.append(f"{name} responded positively ({delta:+.0f}pts)")
            else:
                insights.append(f"{name} became more engaged ({delta:+.0f}pts)")
    
    if not insights:
        return None
    
    # Add behavioral context if available
    behavioral_notes = []
    if behavioral_context:
        for r in significant_reactions:
            pid = r.get("person_id")
            if pid and str(pid) in behavioral_context:
                state = behavioral_context[str(pid)]
                flags = state.get("behavioral_flags", [])
                if "lip_compression" in flags:
                    behavioral_notes.append(f"{r.get('person_name', '?')} showed lip compression")
                if "gaze_aversion" in flags:
                    behavioral_notes.append(f"{r.get('person_name', '?')} broke eye contact")
                if "freeze_response" in flags:
                    behavioral_notes.append(f"{r.get('person_name', '?')} showed freeze response")
    
    result = f"When {speaker_name} said this: {'; '.join(insights)}"
    if behavioral_notes:
        result += f" | Body language: {'; '.join(behavioral_notes)}"
    
    return result

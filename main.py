import streamlit as st
import numpy as np
import pandas as pd
import re
from typing import List, Dict, Any, Tuple
from collections import Counter
import plotly.graph_objects as go
import plotly.express as px
from datetime import timedelta

st.set_page_config(
    page_title="TranscriptAI Segmenter",
    page_icon="🎙️",
    layout="wide"
)


class TranscriptSegmenter:
    """Advanced transcript segmentation with speaker and timestamp support"""

    def __init__(self, mu=8.0, sigma=2.0, gamma=0.5, r=1.0):
        self.mu = mu
        self.sigma = sigma
        self.gamma = gamma
        self.r = r
        self.segments = []
        self.segment_words = []
        self.timestamps = []
        self.speakers = []

    def parse_transcript(self, text: str, format_type: str = "auto") -> None:
        """Parse transcript with timestamps and speakers"""
        self.segments = []
        self.segment_words = []
        self.timestamps = []
        self.speakers = []

        lines = text.strip().split('\n')

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Parse different formats
            # Format 1: [00:00:12] Speaker Name: Text here
            # Format 2: 00:00:12 - Speaker Name: Text here
            # Format 3: Speaker Name [00:00:12]: Text here

            timestamp = None
            speaker = "Unknown"
            content = line

            # Try to extract timestamp
            ts_match = re.search(r'\[?(\d{1,2}:?\d{2}:\d{2})\]?', line)
            if ts_match:
                timestamp = ts_match.group(1)
                content = re.sub(r'\[?\d{1,2}:?\d{2}:\d{2}\]?', '', line)

            # Try to extract speaker
            speaker_match = re.match(r'([A-Za-z\s]+):', content)
            if speaker_match:
                speaker = speaker_match.group(1).strip()
                content = content[len(speaker_match.group(0)):].strip()

            if len(content) > 5:
                self.segments.append(content)
                self.timestamps.append(timestamp)
                self.speakers.append(speaker)

                # Tokenize words
                words = []
                for word in content.split():
                    clean_word = re.sub(r'[^\w\s]', '', word.lower())
                    if len(clean_word) > 1:
                        words.append(clean_word)
                self.segment_words.append(words)

    def calculate_similarity(self, words1: List[str], words2: List[str]) -> float:
        """Calculate Jaccard similarity"""
        if not words1 or not words2:
            return 0.0

        set1 = set(words1)
        set2 = set(words2)

        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))

        return intersection / union if union > 0 else 0.0

    def calculate_segment_density(self, start: int, end: int) -> float:
        """Calculate normalized density with speaker awareness"""
        if start > end:
            return 0.0

        segment_length = end - start + 1
        if segment_length <= 0:
            return 0.0

        total_similarity = 0.0
        comparisons = 0

        # Bonus for speaker consistency
        speakers_in_segment = set(self.speakers[start:end + 1])
        speaker_consistency = 1.0 / len(speakers_in_segment) if speakers_in_segment else 0.5

        for i in range(start, end + 1):
            for j in range(i, end + 1):
                if i == j:
                    total_similarity += 1.0
                else:
                    similarity = self.calculate_similarity(
                        self.segment_words[i],
                        self.segment_words[j]
                    )
                    total_similarity += similarity
                comparisons += 1

        density = total_similarity / comparisons if comparisons > 0 else 0.0
        # Adjust density with speaker consistency
        adjusted_density = density * (0.7 + 0.3 * speaker_consistency)
        normalized_density = adjusted_density / (segment_length ** self.r)

        return normalized_density

    def segment_transcript(self) -> List[int]:
        """Perform transcript segmentation using dynamic programming"""
        T = len(self.segments)
        if T == 0:
            return []
        if T == 1:
            return [-1, 0]

        # Initialize DP arrays
        C = [float('inf')] * T
        prev = [-1] * T

        C[0] = 0.0

        for t in range(T):
            for s in range(t + 1):
                segment_length = t - s + 1

                # Length cost
                length_cost = (self.gamma *
                               (segment_length - self.mu) ** 2 /
                               (2.0 * self.sigma ** 2))

                # Similarity cost
                density = self.calculate_segment_density(s, t)
                similarity_cost = (1.0 - self.gamma) * (1.0 - density)

                # Total cost
                previous_cost = 0.0 if s == 0 else C[s - 1]
                total_cost = previous_cost + length_cost + similarity_cost

                if total_cost < C[t]:
                    C[t] = total_cost
                    prev[t] = s - 1

        # Extract boundaries
        boundaries = []
        current = T - 1

        boundaries.append(current)
        while current >= 0 and prev[current] >= 0:
            boundaries.append(prev[current])
            current = prev[current]
        boundaries.append(-1)

        boundaries.reverse()
        return boundaries

    def get_topic_segments(self, boundaries: List[int]) -> List[Dict]:
        """Convert boundaries to topic segments with rich metadata"""
        topic_segments = []

        for i in range(len(boundaries) - 1):
            start = boundaries[i] + 1
            end = boundaries[i + 1]

            if start <= end:
                # Combine text
                segment_lines = []
                for j in range(start, end + 1):
                    ts = self.timestamps[j] if self.timestamps[j] else "N/A"
                    speaker = self.speakers[j]
                    text = self.segments[j]
                    segment_lines.append({
                        'timestamp': ts,
                        'speaker': speaker,
                        'text': text
                    })

                full_text = " ".join([line['text'] for line in segment_lines])

                # Extract keywords
                words = []
                for j in range(start, end + 1):
                    words.extend(self.segment_words[j])

                word_freq = Counter(words)
                top_keywords = [word for word, _ in word_freq.most_common(5)]

                # Get speaker distribution
                segment_speakers = [self.speakers[j] for j in range(start, end + 1)]
                speaker_counts = Counter(segment_speakers)

                # Time range
                start_time = self.timestamps[start] if self.timestamps[start] else "00:00:00"
                end_time = self.timestamps[end] if self.timestamps[end] else "00:00:00"

                topic_segments.append({
                    'segment_id': i,
                    'title': f"Topic {i + 1}",
                    'start_time': start_time,
                    'end_time': end_time,
                    'lines': segment_lines,
                    'full_text': full_text,
                    'num_lines': end - start + 1,
                    'word_count': len(full_text.split()),
                    'keywords': top_keywords,
                    'speakers': dict(speaker_counts),
                    'primary_speaker': speaker_counts.most_common(1)[0][0] if speaker_counts else "Unknown"
                })

        return topic_segments

    def segment(self, text: str, format_type: str = "auto") -> List[Dict]:
        """Main segmentation method"""
        self.parse_transcript(text, format_type)
        boundaries = self.segment_transcript()
        return self.get_topic_segments(boundaries)


def generate_topic_title(keywords: List[str], text: str) -> str:
    """Generate a topic title from keywords and text"""
    if not keywords:
        return "General Discussion"

    # Simple title generation
    primary_topics = keywords[:2]
    return " & ".join([word.capitalize() for word in primary_topics])


def format_timestamp(ts: str) -> str:
    """Format timestamp for display"""
    if not ts or ts == "N/A":
        return "00:00"
    return ts


def export_to_youtube_chapters(segments: List[Dict]) -> str:
    """Export segments as YouTube chapter format"""
    chapters = "YouTube Chapters:\n\n"
    for segment in segments:
        title = generate_topic_title(segment['keywords'], segment['full_text'])
        timestamp = segment['start_time']
        chapters += f"{timestamp} - {title}\n"
    return chapters


# Initialize session state
if 'segments' not in st.session_state:
    st.session_state.segments = []
if 'current_transcript' not in st.session_state:
    st.session_state.current_transcript = ""


def main():
    # Custom CSS
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.8rem;
        color: #ff4b4b;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 700;
    }
    .segment-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .speaker-badge {
        display: inline-block;
        background-color: #4CAF50;
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        margin: 0.2rem;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .timestamp-badge {
        display: inline-block;
        background-color: #2196F3;
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 15px;
        font-size: 0.85rem;
        font-family: monospace;
    }
    .keyword-badge {
        display: inline-block;
        background-color: #ff9800;
        color: white;
        padding: 0.3rem 0.6rem;
        border-radius: 12px;
        margin: 0.2rem;
        font-size: 0.8rem;
    }
    .line-item {
        background-color: #f8f9fa;
        padding: 0.8rem;
        margin: 0.5rem 0;
        border-left: 3px solid #667eea;
        border-radius: 4px;
    }
    </style>
    """, unsafe_allow_html=True)

    # Header
    st.markdown('<h1 class="main-header">🎙️ TranscriptAI Segmenter</h1>', unsafe_allow_html=True)
    st.markdown("### AI-Powered Transcript Segmentation for YouTube, Podcasts, Meetings & Interviews")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")

        st.subheader("Segmentation Parameters")
        mu = st.slider("Target Segment Size", 4.0, 15.0, 8.0, 0.5,
                       help="Preferred number of statements per topic")
        sigma = st.slider("Size Flexibility", 1.0, 5.0, 2.0, 0.1,
                          help="How much variance in segment size")
        gamma = st.slider("Coherence vs Length", 0.0, 1.0, 0.5, 0.05,
                          help="0=prioritize topic coherence, 1=prioritize segment length")
        r_param = st.slider("Density Weight", 0.5, 2.0, 1.0, 0.1)

        st.markdown("---")

        st.subheader("💼 Perfect For:")
        st.markdown("""
        - 📺 **YouTube Videos** - Auto chapters
        - 🎤 **Podcasts** - Episode segments
        - 💼 **Business Meetings** - Topic tracking
        - 🎓 **Interviews** - Question grouping
        - 📞 **Sales Calls** - Conversation flow
        - 🎬 **Webinars** - Section markers
        """)

        st.markdown("---")

        if st.session_state.segments:
            stats = {
                'Total Segments': len(st.session_state.segments),
                'Avg Lines/Topic': f"{np.mean([s['num_lines'] for s in st.session_state.segments]):.1f}",
                'Total Speakers': len(set([sp for s in st.session_state.segments for sp in s['speakers'].keys()]))
            }

            for label, value in stats.items():
                st.metric(label, value)

    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["📝 Input Transcript", "🎯 Topic Segments", "📊 Analytics", "💼 Export"])

    with tab1:
        st.header("Upload or Paste Transcript")

        col1, col2 = st.columns([2, 1])

        with col1:
            input_method = st.radio(
                "Input Method:",
                ["Paste Transcript", "Use Demo Transcript", "Upload File (.txt, .srt)"],
                horizontal=True
            )

        with col2:
            format_help = st.selectbox(
                "Transcript Format:",
                ["Auto-detect", "[HH:MM:SS] Speaker: Text", "HH:MM:SS - Speaker: Text", "Speaker [HH:MM:SS]: Text"]
            )

        if input_method == "Upload File (.txt, .srt)":
            uploaded_file = st.file_uploader("Choose transcript file", type=['txt', 'srt'])
            if uploaded_file:
                transcript_text = uploaded_file.read().decode('utf-8')
                st.text_area("Transcript Preview:", transcript_text, height=400)
            else:
                transcript_text = ""

        elif input_method == "Use Demo Transcript":
            demo_transcript = """[00:00:15] Sarah: Welcome everyone to today's product strategy meeting. We have a lot to cover, so let's dive right in.

[00:00:25] Sarah: First item on our agenda is the Q4 roadmap. We need to finalize our feature priorities for the next quarter.

[00:00:35] John: Thanks Sarah. I've been analyzing user feedback and I think we should prioritize the mobile app improvements. We're seeing a 40% increase in mobile traffic.

[00:00:50] John: The main pain points are around the checkout process and load times. Users are dropping off at a concerning rate.

[00:01:05] Emily: I agree with John on mobile being critical. However, I want to flag that our enterprise clients are asking for advanced analytics features.

[00:01:18] Emily: We have three major contracts that could be at risk if we don't deliver on the analytics dashboard by end of Q4.

[00:01:30] Sarah: Both are valid points. Let's break this down. What's the estimated development time for each?

[00:01:40] John: Mobile improvements would take about 6 weeks with our current team. That includes testing and deployment.

[00:01:52] Emily: Analytics dashboard is more complex. We're looking at 8-10 weeks minimum, plus integration work.

[00:02:05] Sarah: Okay, so timeline-wise they're both substantial. What about revenue impact?

[00:02:15] Michael: I can speak to that. The enterprise contracts Emily mentioned represent about $2M in annual recurring revenue.

[00:02:28] Michael: On the mobile side, if we can reduce cart abandonment by even 10%, we're looking at approximately $500K additional revenue quarterly.

[00:02:42] Michael: So both are significant, but enterprise has higher immediate impact. However, mobile has better long-term scalability.

[00:02:55] Sarah: This is helpful context. Let's think about resource allocation. Can we parallel track these?

[00:03:08] John: We'd need to bring in contractors for mobile if we want to do both simultaneously. That adds cost but keeps timeline.

[00:03:20] Emily: I'd prefer not to split the team. Quality tends to suffer when we're juggling too many priorities.

[00:03:32] Sarah: Fair point Emily. What if we sequence them - analytics first, then mobile in Q1?

[00:03:45] John: That works from a technical perspective. We could start planning mobile work while analytics is in development.

[00:03:58] Michael: From a business standpoint, I'd support that approach. Securing the enterprise revenue first gives us more budget for Q1 initiatives.

[00:04:12] Sarah: Alright, let's move forward with that plan. Emily, you'll lead the analytics project. John, start the mobile discovery phase.

[00:04:25] Sarah: Now let's talk about marketing strategy. We need to align our messaging with these product updates.

[00:04:38] Lisa: I've been working on positioning for both features. For analytics, we're targeting VP-level decision makers in enterprise.

[00:04:52] Lisa: The messaging focuses on data-driven insights and ROI optimization. We're seeing good engagement on LinkedIn with this angle.

[00:05:05] Lisa: For mobile, we're going consumer-focused. Social media campaigns, influencer partnerships, and app store optimization.

[00:05:18] Michael: What's the budget breakdown looking like?

[00:05:28] Lisa: We're allocating 60% to enterprise analytics launch and 40% to mobile pre-launch buzz building.

[00:05:40] Sarah: Makes sense. How are we tracking success metrics?

[00:05:52] Lisa: For enterprise, we're tracking demo requests, trial signups, and conversion rates. For mobile, it's downloads, activation rates, and retention.

[00:06:05] Sarah: Excellent. Last topic before we wrap - customer support preparedness.

[00:06:18] Tom: We're scaling up the support team. Adding 5 new agents before the analytics launch.

[00:06:30] Tom: We're also building out a comprehensive knowledge base and video tutorials for both features.

[00:06:42] Sarah: Perfect. Any other concerns or questions before we adjourn?

[00:06:55] Emily: Just want to confirm the weekly check-in schedule. Same time next week?

[00:07:05] Sarah: Yes, let's keep the weekly cadence. Thanks everyone for a productive meeting."""

            transcript_text = demo_transcript
            st.text_area("Demo Transcript:", transcript_text, height=400, disabled=True)

            st.info(
                "📺 This demo shows a typical **product strategy meeting** with 5 speakers discussing roadmap priorities")

        else:
            transcript_text = st.text_area(
                "Paste your transcript here:",
                height=400,
                placeholder="""Format examples:

[00:01:23] John: This is what I wanted to discuss today.
[00:01:35] Sarah: I completely agree with that point.

Or:

00:01:23 - John: This is what I wanted to discuss today.
00:01:35 - Sarah: I completely agree with that point.

Or:

John [00:01:23]: This is what I wanted to discuss today.
Sarah [00:01:35]: I completely agree with that point."""
            )

        col1, col2, col3 = st.columns([1, 2, 1])

        with col1:
            if st.button("🚀 Segment Transcript", type="primary", use_container_width=True):
                if transcript_text and transcript_text.strip():
                    with st.spinner("🤖 AI is analyzing conversation flow..."):
                        segmenter = TranscriptSegmenter(mu=mu, sigma=sigma, gamma=gamma, r=r_param)
                        st.session_state.segments = segmenter.segment(transcript_text)
                        st.session_state.current_transcript = transcript_text
                    st.success(f"✅ Found {len(st.session_state.segments)} distinct topics!")
                    st.balloons()
                    st.rerun()
                else:
                    st.warning("⚠️ Please enter a transcript first!")

        with col2:
            if transcript_text:
                lines = len([l for l in transcript_text.split('\n') if l.strip()])
                words = len(transcript_text.split())
                st.info(f"📊 Transcript: {lines} lines, ~{words} words")

    with tab2:
        st.header("🎯 AI-Detected Topic Segments")

        if not st.session_state.segments:
            st.info("👈 Process a transcript first to see topic segments!")
        else:
            st.success(f"🎉 Found {len(st.session_state.segments)} distinct conversation topics")

            # Display each segment
            for idx, segment in enumerate(st.session_state.segments):
                topic_title = generate_topic_title(segment['keywords'], segment['full_text'])

                with st.container():
                    # Header with gradient background
                    st.markdown(f"""
                    <div class="segment-card">
                        <h2>🎯 Topic {segment['segment_id'] + 1}: {topic_title}</h2>
                    </div>
                    """, unsafe_allow_html=True)

                    # Metadata
                    col1, col2, col3, col4 = st.columns(4)

                    with col1:
                        st.markdown(f"""
                        <div class="timestamp-badge">
                            ⏱️ {segment['start_time']} - {segment['end_time']}
                        </div>
                        """, unsafe_allow_html=True)

                    with col2:
                        st.metric("Lines", segment['num_lines'])

                    with col3:
                        st.metric("Words", segment['word_count'])

                    with col4:
                        st.metric("Speakers", len(segment['speakers']))

                    # Keywords
                    st.markdown("**🔑 Key Topics:**")
                    keywords_html = "".join([f'<span class="keyword-badge">{kw}</span>' for kw in segment['keywords']])
                    st.markdown(keywords_html, unsafe_allow_html=True)

                    # Speakers
                    st.markdown("**👥 Speaker Breakdown:**")
                    speakers_html = "".join([
                        f'<span class="speaker-badge">{speaker}: {count} lines</span>'
                        for speaker, count in segment['speakers'].items()
                    ])
                    st.markdown(speakers_html, unsafe_allow_html=True)

                    # Transcript lines
                    with st.expander(f"📜 View Full Transcript ({segment['num_lines']} lines)", expanded=False):
                        for line in segment['lines']:
                            st.markdown(f"""
                            <div class="line-item">
                                <strong style="color: #667eea;">[{line['timestamp']}] {line['speaker']}:</strong>
                                {line['text']}
                            </div>
                            """, unsafe_allow_html=True)

                    # Auto-summary
                    st.markdown("**📝 AI Summary:**")
                    sentences = segment['full_text'].split('.')[:2]
                    summary = '. '.join(sentences) + '.'
                    st.info(summary)

                    st.markdown("---")

    with tab3:
        st.header("📊 Transcript Analytics")

        if not st.session_state.segments:
            st.info("👈 Process a transcript first to see analytics!")
        else:
            # Overall statistics
            col1, col2, col3, col4 = st.columns(4)

            total_topics = len(st.session_state.segments)
            all_speakers = set()
            total_lines = 0
            total_words = 0

            for seg in st.session_state.segments:
                all_speakers.update(seg['speakers'].keys())
                total_lines += seg['num_lines']
                total_words += seg['word_count']

            with col1:
                st.metric("Total Topics", total_topics)
            with col2:
                st.metric("Total Speakers", len(all_speakers))
            with col3:
                st.metric("Total Lines", total_lines)
            with col4:
                st.metric("Total Words", total_words)

            # Visualizations
            st.subheader("📈 Topic Distribution")

            col1, col2 = st.columns(2)

            with col1:
                # Lines per topic
                topic_nums = [f"Topic {s['segment_id'] + 1}" for s in st.session_state.segments]
                line_counts = [s['num_lines'] for s in st.session_state.segments]

                fig1 = go.Figure(data=[
                    go.Bar(
                        x=topic_nums,
                        y=line_counts,
                        marker_color='#667eea',
                        text=line_counts,
                        textposition='auto',
                    )
                ])

                fig1.update_layout(
                    title="Lines per Topic",
                    xaxis_title="Topic",
                    yaxis_title="Number of Lines",
                    showlegend=False,
                    height=400
                )

                st.plotly_chart(fig1, use_container_width=True)

            with col2:
                # Speaker participation
                speaker_totals = Counter()
                for seg in st.session_state.segments:
                    speaker_totals.update(seg['speakers'])

                fig2 = go.Figure(data=[
                    go.Pie(
                        labels=list(speaker_totals.keys()),
                        values=list(speaker_totals.values()),
                        hole=0.3,
                        marker_colors=px.colors.qualitative.Set3
                    )
                ])

                fig2.update_layout(
                    title="Speaker Participation",
                    height=400
                )

                st.plotly_chart(fig2, use_container_width=True)

            # Timeline view
            st.subheader("⏱️ Conversation Timeline")

            timeline_data = []
            for seg in st.session_state.segments:
                topic_title = generate_topic_title(seg['keywords'], seg['full_text'])
                timeline_data.append({
                    'Topic': f"Topic {seg['segment_id'] + 1}",
                    'Title': topic_title,
                    'Start': seg['start_time'],
                    'End': seg['end_time'],
                    'Lines': seg['num_lines'],
                    'Primary Speaker': seg['primary_speaker']
                })

            df_timeline = pd.DataFrame(timeline_data)
            st.dataframe(df_timeline, use_container_width=True, hide_index=True)

            # Speaker matrix
            st.subheader("👥 Speaker-Topic Matrix")

            speaker_topic_matrix = []
            all_speakers_list = sorted(list(all_speakers))

            for speaker in all_speakers_list:
                row = {'Speaker': speaker}
                for seg in st.session_state.segments:
                    topic_name = f"Topic {seg['segment_id'] + 1}"
                    row[topic_name] = seg['speakers'].get(speaker, 0)
                speaker_topic_matrix.append(row)

            df_matrix = pd.DataFrame(speaker_topic_matrix)
            st.dataframe(df_matrix, use_container_width=True, hide_index=True)

    with tab4:
        st.header("💼 Export & Integration")

        if not st.session_state.segments:
            st.info("👈 Process a transcript first to export results!")
        else:
            st.markdown("### Choose Export Format:")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("📺 YouTube Chapters")
                youtube_chapters = export_to_youtube_chapters(st.session_state.segments)
                st.text_area("YouTube Description Format:", youtube_chapters, height=300)

                st.download_button(
                    label="📥 Download YouTube Chapters",
                    data=youtube_chapters,
                    file_name="youtube_chapters.txt",
                    mime="text/plain",
                    use_container_width=True
                )

                st.info("💡 Copy and paste directly into your YouTube video description!")

            with col2:
                st.subheader("📋 Full Report")

                # Generate full report
                report = "TRANSCRIPT SEGMENTATION REPORT\n"
                report += "=" * 60 + "\n\n"
                report += f"Total Topics: {len(st.session_state.segments)}\n"
                report += f"Total Speakers: {len(all_speakers)}\n"
                report += f"Duration: {st.session_state.segments[0]['start_time']} - {st.session_state.segments[-1]['end_time']}\n\n"

                for seg in st.session_state.segments:
                    topic_title = generate_topic_title(seg['keywords'], seg['full_text'])
                    report += f"\n{'=' * 60}\n"
                    report += f"TOPIC {seg['segment_id'] + 1}: {topic_title.upper()}\n"
                    report += f"{'=' * 60}\n"
                    report += f"Time: {seg['start_time']} - {seg['end_time']}\n"
                    report += f"Lines: {seg['num_lines']} | Words: {seg['word_count']}\n"
                    report += f"Speakers: {', '.join(seg['speakers'].keys())}\n"
                    report += f"Keywords: {', '.join(seg['keywords'])}\n\n"
                    report += "TRANSCRIPT:\n"
                    for line in seg['lines']:
                        report += f"[{line['timestamp']}] {line['speaker']}: {line['text']}\n"
                    report += "\n"

                st.text_area("Full Report:", report, height=300)

                st.download_button(
                    label="📥 Download Full Report",
                    data=report,
                    file_name="transcript_analysis.txt",
                    mime="text/plain",
                    use_container_width=True
                )

            st.markdown("---")

            # Additional export formats
            st.markdown("### 🔧 Additional Export Options")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**📊 CSV Export**")
                st.markdown("Spreadsheet-friendly format")

                csv_data = []
                for seg in st.session_state.segments:
                    topic_title = generate_topic_title(seg['keywords'], seg['full_text'])
                    csv_data.append({
                        'Topic_ID': seg['segment_id'] + 1,
                        'Title': topic_title,
                        'Start_Time': seg['start_time'],
                        'End_Time': seg['end_time'],
                        'Lines': seg['num_lines'],
                        'Words': seg['word_count'],
                        'Primary_Speaker': seg['primary_speaker'],
                        'Keywords': ', '.join(seg['keywords'])
                    })

                df_export = pd.DataFrame(csv_data)
                csv_string = df_export.to_csv(index=False)

                st.download_button(
                    label="📥 Download CSV",
                    data=csv_string,
                    file_name="transcript_segments.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            with col2:
                st.markdown("**🎬 SRT Subtitles**")
                st.markdown("Video subtitle format")

                srt_content = ""
                counter = 1
                for seg in st.session_state.segments:
                    topic_title = generate_topic_title(seg['keywords'], seg['full_text'])
                    srt_content += f"{counter}\n"
                    srt_content += f"{seg['start_time']},000 --> {seg['end_time']},000\n"
                    srt_content += f"[{topic_title}]\n\n"
                    counter += 1

                st.download_button(
                    label="📥 Download SRT",
                    data=srt_content,
                    file_name="chapters.srt",
                    mime="text/plain",
                    use_container_width=True
                )

            with col3:
                st.markdown("**📝 Meeting Notes**")
                st.markdown("Action items & summary")

                meeting_notes = "MEETING NOTES\n"
                meeting_notes += "=" * 60 + "\n\n"
                meeting_notes += f"Date: [Add Date]\n"
                meeting_notes += f"Attendees: {', '.join(sorted(all_speakers))}\n"
                meeting_notes += f"Duration: {st.session_state.segments[0]['start_time']} - {st.session_state.segments[-1]['end_time']}\n\n"
                meeting_notes += "TOPICS DISCUSSED:\n\n"

                for seg in st.session_state.segments:
                    topic_title = generate_topic_title(seg['keywords'], seg['full_text'])
                    meeting_notes += f"{seg['segment_id'] + 1}. {topic_title} ({seg['start_time']})\n"
                    meeting_notes += f"   - Primary Speaker: {seg['primary_speaker']}\n"
                    meeting_notes += f"   - Key Points: {', '.join(seg['keywords'])}\n\n"

                meeting_notes += "\nACTION ITEMS:\n"
                meeting_notes += "[ ] [Add action items here]\n\n"
                meeting_notes += "NEXT STEPS:\n"
                meeting_notes += "[ ] [Add next steps here]\n"

                st.download_button(
                    label="📥 Download Notes",
                    data=meeting_notes,
                    file_name="meeting_notes.txt",
                    mime="text/plain",
                    use_container_width=True
                )

            st.markdown("---")

            # Integration guides
            st.markdown("### 🚀 Integration Guides")

            with st.expander("📺 YouTube Integration Guide"):
                st.markdown("""
                **How to add chapters to your YouTube video:**

                1. **Download YouTube Chapters** (above)
                2. Open your video in **YouTube Studio**
                3. Go to **Details** tab
                4. Scroll to **Description**
                5. **Paste the chapters** at the beginning or end
                6. Click **Save**

                ✨ **Pro Tips:**
                - First timestamp must start at 0:00
                - Minimum 3 chapters required
                - Each chapter must be at least 10 seconds
                - Improves viewer retention and SEO!

                **Example:**
                ```
                0:00 - Introduction & Overview
                1:23 - Main Discussion Points
                5:45 - Q&A Session
                ```
                """)

            with st.expander("🎤 Podcast Platform Integration"):
                st.markdown("""
                **Use segments for podcast show notes:**

                **Spotify for Podcasters:**
                - Copy chapter timestamps
                - Add to episode description
                - Enhance discoverability

                **Apple Podcasts:**
                - Use full report for show notes
                - Include speaker names and topics
                - Link to specific timestamps

                **RSS Feed:**
                - Export CSV for automated chapter insertion
                - Use for podcast:chapters tag
                """)

            with st.expander("💼 Business Tools Integration"):
                st.markdown("""
                **Connect with your workflow:**

                **Notion:**
                - Import CSV as database
                - Create meeting notes template
                - Link to recordings

                **Slack:**
                - Share meeting notes in channels
                - Create threaded discussions per topic
                - Tag relevant team members

                **Google Docs:**
                - Paste full report
                - Collaborate on action items
                - Share with stakeholders

                **Zoom/Teams:**
                - Add to meeting recordings
                - Include in follow-up emails
                - Archive for compliance
                """)

            with st.expander("🔌 API & Automation"):
                st.markdown("""
                **Automate your workflow:**

                **Python Integration:**
                ```python
                # Use the TranscriptSegmenter class
                from transcript_segmenter import TranscriptSegmenter

                segmenter = TranscriptSegmenter()
                segments = segmenter.segment(transcript_text)

                # Export to your format
                for seg in segments:
                    print(f"{seg['start_time']} - {seg['title']}")
                ```

                **Zapier Integration:**
                - Trigger: New transcript uploaded
                - Action: Segment and export
                - Send to Slack/Email/Database

                **Make.com (Integromat):**
                - Connect to YouTube API
                - Auto-generate chapters
                - Update video description
                """)


if __name__ == "__main__":
    main()
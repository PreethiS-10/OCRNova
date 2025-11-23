import streamlit as st
import numpy as np
import pandas as pd
import re
from typing import List, Dict, Any, Tuple
from collections import Counter
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.graph_objects as go
import plotly.express as px

# Set page configuration
st.set_page_config(
    page_title="OCR Nova - Text Correction Engine",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)


class TextNormalizer:
    """Advanced text normalization and correction for OCR outputs"""

    def __init__(self):
        # Common OCR character substitutions
        self.char_corrections = {
            '0': 'O', 'l': '1', 'I': '1', 'O': '0',
            '5': 'S', 'S': '5', '8': 'B', 'B': '8',
            '|': 'I', 'i': '1', 'Z': '2', '2': 'Z'
        }

        # Common OCR word corrections
        self.word_corrections = {
            'teh': 'the', 'taht': 'that', 'recieve': 'receive',
            'occured': 'occurred', 'untill': 'until', 'dont': "don't",
            'cant': "can't", 'wont': "won't", 'adn': 'and'
        }

    def normalize_spacing(self, text: str) -> str:
        """Fix inconsistent spacing"""
        # Remove multiple spaces
        text = re.sub(r'\s+', ' ', text)
        # Fix spacing around punctuation
        text = re.sub(r'\s+([.,;:!?])', r'\1', text)
        text = re.sub(r'([.,;:!?])([A-Za-z])', r'\1 \2', text)
        return text.strip()

    def fix_line_breaks(self, text: str) -> str:
        """Fix broken words across lines"""
        # Remove hyphenation at line breaks
        text = re.sub(r'-\s*\n\s*', '', text)
        # Join broken words
        text = re.sub(r'(\w+)\n(\w+)', r'\1\2', text)
        return text

    def correct_common_errors(self, text: str) -> str:
        """Apply common OCR error corrections"""
        words = text.split()
        corrected_words = []

        for word in words:
            # Check if word needs correction
            lower_word = word.lower()
            if lower_word in self.word_corrections:
                corrected_words.append(self.word_corrections[lower_word])
            else:
                corrected_words.append(word)

        return ' '.join(corrected_words)

    def remove_artifacts(self, text: str) -> str:
        """Remove OCR artifacts and noise"""
        # Remove single random characters
        text = re.sub(r'\b[^\w\s]{1,2}\b', '', text)
        # Remove repeated punctuation
        text = re.sub(r'([.,;:!?])\1+', r'\1', text)
        # Remove excessive newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text

    def normalize(self, text: str) -> str:
        """Apply all normalizations"""
        text = self.fix_line_breaks(text)
        text = self.remove_artifacts(text)
        text = self.normalize_spacing(text)
        text = self.correct_common_errors(text)
        return text


class IntelligentMerger:
    """Merge multiple OCR readings intelligently"""

    def __init__(self):
        self.normalizer = TextNormalizer()

    def calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two texts"""
        # Use sequence matcher for character-level similarity
        seq_matcher = difflib.SequenceMatcher(None, text1.lower(), text2.lower())
        return seq_matcher.ratio()

    def align_texts(self, texts: List[str]) -> List[List[str]]:
        """Align multiple text versions for comparison"""
        if not texts:
            return []

        # Split into sentences
        aligned = []
        max_sentences = max(len(t.split('.')) for t in texts)

        for i in range(max_sentences):
            sentence_group = []
            for text in texts:
                sentences = text.split('.')
                if i < len(sentences):
                    sentence_group.append(sentences[i].strip())
                else:
                    sentence_group.append("")
            aligned.append(sentence_group)

        return aligned

    def vote_best_word(self, word_variants: List[str]) -> str:
        """Choose the best word from multiple variants"""
        # Remove empty strings
        word_variants = [w for w in word_variants if w]

        if not word_variants:
            return ""

        # Count occurrences
        word_counts = Counter(word_variants)

        # If there's a clear majority, use it
        most_common = word_counts.most_common(1)[0]
        if most_common[1] > len(word_variants) / 2:
            return most_common[0]

        # Otherwise, choose the longest/most complete word
        return max(word_variants, key=len)

    def merge_texts(self, texts: List[str], sources: List[str]) -> Dict[str, Any]:
        """Merge multiple OCR readings into best version"""
        if not texts:
            return {'merged_text': '', 'confidence': 0, 'sources': []}

        # Normalize all texts
        normalized_texts = [self.normalizer.normalize(t) for t in texts]

        # Find the longest text as base
        base_idx = np.argmax([len(t) for t in normalized_texts])
        base_text = normalized_texts[base_idx]

        # Word-level merging
        base_words = base_text.split()

        # Compare with other versions
        all_word_variants = [[] for _ in range(len(base_words))]

        for text in normalized_texts:
            words = text.split()
            for i, word in enumerate(words):
                if i < len(all_word_variants):
                    all_word_variants[i].append(word)

        # Vote for best words
        merged_words = []
        confidence_scores = []

        for variants in all_word_variants:
            if variants:
                best_word = self.vote_best_word(variants)
                merged_words.append(best_word)
                # Confidence based on agreement
                agreement = variants.count(best_word) / len(variants)
                confidence_scores.append(agreement)

        merged_text = ' '.join(merged_words)
        avg_confidence = np.mean(confidence_scores) if confidence_scores else 0

        return {
            'merged_text': merged_text,
            'confidence': avg_confidence * 100,
            'sources': sources,
            'num_variants': len(texts),
            'improvements': self._calculate_improvements(texts, merged_text)
        }

    def _calculate_improvements(self, original_texts: List[str], merged_text: str) -> Dict:
        """Calculate improvement metrics"""
        improvements = {
            'length_increase': 0,
            'completeness': 0,
            'consistency': 0
        }

        if original_texts:
            avg_original_length = np.mean([len(t) for t in original_texts])
            improvements['length_increase'] = len(merged_text) - avg_original_length
            improvements['completeness'] = len(merged_text) / max([len(t) for t in original_texts]) * 100

        return improvements


class OCRCorrector:
    """Main OCR correction and consolidation engine"""

    def __init__(self):
        self.normalizer = TextNormalizer()
        self.merger = IntelligentMerger()
        self.ocr_readings = []
        self.corrected_results = []

    def add_ocr_reading(self, text: str, source: str, confidence: float = 0.0):
        """Add a new OCR reading"""
        self.ocr_readings.append({
            'original_text': text,
            'normalized_text': self.normalizer.normalize(text),
            'source': source,
            'confidence': confidence,
            'word_count': len(text.split()),
            'char_count': len(text)
        })

    def cluster_similar_readings(self, similarity_threshold: float = 0.6) -> List[List[int]]:
        """Group similar OCR readings together"""
        if len(self.ocr_readings) < 2:
            return [[0]] if self.ocr_readings else []

        # Calculate similarity matrix
        texts = [reading['normalized_text'] for reading in self.ocr_readings]
        n = len(texts)
        similarity_matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(i, n):
                sim = self.merger.calculate_text_similarity(texts[i], texts[j])
                similarity_matrix[i][j] = sim
                similarity_matrix[j][i] = sim

        # Simple clustering based on similarity
        clusters = []
        used = set()

        for i in range(n):
            if i in used:
                continue

            cluster = [i]
            used.add(i)

            for j in range(i + 1, n):
                if j not in used and similarity_matrix[i][j] >= similarity_threshold:
                    cluster.append(j)
                    used.add(j)

            clusters.append(cluster)

        return clusters

    def process_and_correct(self, similarity_threshold: float = 0.6) -> List[Dict]:
        """Process all readings and produce corrected outputs"""
        clusters = self.cluster_similar_readings(similarity_threshold)
        self.corrected_results = []

        for cluster_id, cluster_indices in enumerate(clusters):
            # Get all readings in this cluster
            cluster_texts = [self.ocr_readings[i]['original_text'] for i in cluster_indices]
            cluster_sources = [self.ocr_readings[i]['source'] for i in cluster_indices]
            cluster_confidences = [self.ocr_readings[i]['confidence'] for i in cluster_indices]

            # Merge the readings
            merged_result = self.merger.merge_texts(cluster_texts, cluster_sources)

            # Add cluster information
            merged_result['cluster_id'] = cluster_id
            merged_result['original_readings'] = [
                {
                    'text': self.ocr_readings[i]['original_text'],
                    'source': self.ocr_readings[i]['source'],
                    'confidence': self.ocr_readings[i]['confidence']
                }
                for i in cluster_indices
            ]
            merged_result['avg_original_confidence'] = np.mean(cluster_confidences)

            self.corrected_results.append(merged_result)

        return self.corrected_results

    def get_statistics(self) -> Dict:
        """Get processing statistics"""
        if not self.ocr_readings:
            return {}

        total_readings = len(self.ocr_readings)
        total_clusters = len(self.corrected_results)

        avg_confidence_before = np.mean([r['confidence'] for r in self.ocr_readings])
        avg_confidence_after = np.mean(
            [r['confidence'] for r in self.corrected_results]) if self.corrected_results else 0

        return {
            'total_readings': total_readings,
            'total_clusters': total_clusters,
            'reduction_rate': (1 - total_clusters / total_readings) * 100 if total_readings > 0 else 0,
            'avg_confidence_before': avg_confidence_before,
            'avg_confidence_after': avg_confidence_after,
            'confidence_improvement': avg_confidence_after - avg_confidence_before
        }


# Initialize session state
if 'corrector' not in st.session_state:
    st.session_state.corrector = OCRCorrector()
if 'processed' not in st.session_state:
    st.session_state.processed = False


def main():
    # Custom CSS
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .reading-card {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #ffc107;
        margin: 0.5rem 0;
    }
    .corrected-card {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #28a745;
        margin: 0.5rem 0;
    }
    .improvement-badge {
        background-color: #28a745;
        color: white;
        padding: 0.25rem 0.5rem;
        border-radius: 4px;
        font-size: 0.85rem;
    }
    </style>
    """, unsafe_allow_html=True)

    # Header
    st.markdown('<h1 class="main-header">🔧 OCR Nova - Text Correction Engine</h1>', unsafe_allow_html=True)
    st.markdown("### Transform uneven OCR readings into clean, accurate text")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        similarity_threshold = st.slider(
            "Similarity Threshold",
            min_value=0.1,
            max_value=1.0,
            value=0.6,
            step=0.05,
            help="Higher values require more similarity to group readings together"
        )

        st.markdown("---")

        st.subheader("📊 Quick Stats")
        stats = st.session_state.corrector.get_statistics()
        if stats:
            st.metric("Total Readings", stats['total_readings'])
            st.metric("Clusters Found", stats['total_clusters'])
            st.metric("Reduction Rate", f"{stats['reduction_rate']:.1f}%")
            st.metric("Confidence Gain", f"+{stats['confidence_improvement']:.1f}%")

        st.markdown("---")

        if st.button("🗑️ Clear All Data", type="secondary"):
            st.session_state.corrector = OCRCorrector()
            st.session_state.processed = False
            st.rerun()

    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["📝 Input OCR Readings", "🔍 Process & Correct", "📊 Results Analysis", "🎯 Demo"])

    with tab1:
        st.header("Add OCR Readings")
        st.info("💡 Add multiple OCR readings of the same document from different sources or scans")

        col1, col2 = st.columns([3, 1])

        with col1:
            ocr_text = st.text_area(
                "OCR Text",
                height=150,
                placeholder="Paste OCR output here..."
            )

        with col2:
            source_name = st.text_input("Source Name",
                                        value=f"Reading {len(st.session_state.corrector.ocr_readings) + 1}")
            confidence = st.slider("Confidence", 0, 100, 85)

            if st.button("➕ Add Reading", type="primary"):
                if ocr_text.strip():
                    st.session_state.corrector.add_ocr_reading(
                        ocr_text,
                        source_name,
                        confidence
                    )
                    st.success(f"✅ Added reading from '{source_name}'")
                    st.rerun()

        # Display current readings
        if st.session_state.corrector.ocr_readings:
            st.subheader(f"📚 Current Readings ({len(st.session_state.corrector.ocr_readings)})")

            for i, reading in enumerate(st.session_state.corrector.ocr_readings):
                with st.expander(f"📄 {reading['source']} - Confidence: {reading['confidence']:.0f}%"):
                    st.markdown(f"**Original Text:**")
                    st.text(reading['original_text'][:500] + "..." if len(reading['original_text']) > 500 else reading[
                        'original_text'])
                    st.markdown(f"**Normalized Text:**")
                    st.text(
                        reading['normalized_text'][:500] + "..." if len(reading['normalized_text']) > 500 else reading[
                            'normalized_text'])
                    st.caption(f"Words: {reading['word_count']} | Characters: {reading['char_count']}")

    with tab2:
        st.header("Process and Correct OCR Readings")

        if not st.session_state.corrector.ocr_readings:
            st.warning("⚠️ Please add OCR readings first in the 'Input OCR Readings' tab")
        else:
            col1, col2 = st.columns([1, 3])

            with col1:
                if st.button("🚀 Process All Readings", type="primary", use_container_width=True):
                    with st.spinner("Processing and correcting OCR readings..."):
                        st.session_state.corrector.process_and_correct(similarity_threshold)
                        st.session_state.processed = True
                    st.success("✅ Processing complete!")
                    st.rerun()

            with col2:
                st.info(
                    f"Will process {len(st.session_state.corrector.ocr_readings)} readings with similarity threshold of {similarity_threshold}")

            # Show results
            if st.session_state.processed and st.session_state.corrector.corrected_results:
                st.markdown("---")
                st.subheader("✨ Corrected Results")

                for result in st.session_state.corrector.corrected_results:
                    with st.container():
                        col1, col2, col3 = st.columns([3, 1, 1])

                        with col1:
                            st.markdown(f"### 📋 Cluster {result['cluster_id'] + 1}")
                        with col2:
                            st.markdown(
                                f"<span class='improvement-badge'>Confidence: {result['confidence']:.1f}%</span>",
                                unsafe_allow_html=True)
                        with col3:
                            st.markdown(f"<span class='improvement-badge'>{result['num_variants']} sources</span>",
                                        unsafe_allow_html=True)

                        # Corrected text
                        st.markdown("**🎯 Corrected Text:**")
                        st.markdown(f"<div class='corrected-card'>{result['merged_text']}</div>",
                                    unsafe_allow_html=True)

                        # Original readings comparison
                        with st.expander("📖 View Original Readings"):
                            for orig in result['original_readings']:
                                st.markdown(f"**Source: {orig['source']}** (Confidence: {orig['confidence']:.0f}%)")
                                st.markdown(f"<div class='reading-card'>{orig['text']}</div>", unsafe_allow_html=True)

                        # Improvements
                        st.caption(f"Sources: {', '.join(result['sources'])}")

                        st.markdown("---")

                # Download results
                consolidated_text = "\n\n".join([
                    f"Cluster {r['cluster_id'] + 1}:\n{r['merged_text']}\n(Confidence: {r['confidence']:.1f}%, Sources: {', '.join(r['sources'])})"
                    for r in st.session_state.corrector.corrected_results
                ])

                st.download_button(
                    label="📥 Download Corrected Text",
                    data=consolidated_text,
                    file_name="ocr_corrected_output.txt",
                    mime="text/plain"
                )

    with tab3:
        st.header("Results Analysis")

        if not st.session_state.processed:
            st.info("Process OCR readings first to see analysis")
        else:
            stats = st.session_state.corrector.get_statistics()

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Original Readings", stats['total_readings'])
                st.metric("After Clustering", stats['total_clusters'])

            with col2:
                st.metric("Reduction Rate", f"{stats['reduction_rate']:.1f}%")
                st.metric("Space Saved", f"{int(stats['reduction_rate'])}%")

            with col3:
                st.metric("Confidence Before", f"{stats['avg_confidence_before']:.1f}%")
                st.metric("Confidence After", f"{stats['avg_confidence_after']:.1f}%",
                          delta=f"+{stats['confidence_improvement']:.1f}%")

            # Visualization
            st.subheader("📈 Processing Visualization")

            # Cluster sizes
            cluster_sizes = [len(r['original_readings']) for r in st.session_state.corrector.corrected_results]

            fig = go.Figure(data=[
                go.Bar(
                    x=[f"Cluster {i + 1}" for i in range(len(cluster_sizes))],
                    y=cluster_sizes,
                    marker_color='lightblue',
                    text=cluster_sizes,
                    textposition='auto',
                )
            ])

            fig.update_layout(
                title="Number of Readings per Cluster",
                xaxis_title="Cluster",
                yaxis_title="Number of Readings",
                showlegend=False
            )

            st.plotly_chart(fig, use_container_width=True)

            # Confidence comparison
            if st.session_state.corrector.corrected_results:
                fig2 = go.Figure()

                for result in st.session_state.corrector.corrected_results:
                    original_confs = [r['confidence'] for r in result['original_readings']]
                    fig2.add_trace(go.Box(
                        y=original_confs,
                        name=f"Cluster {result['cluster_id'] + 1} (Before)",
                        boxmean='sd'
                    ))

                fig2.update_layout(
                    title="Confidence Distribution by Cluster",
                    yaxis_title="Confidence (%)",
                    showlegend=True
                )

                st.plotly_chart(fig2, use_container_width=True)

    with tab4:
        st.header("🎯 Quick Demo")
        st.info("Try OCR Nova with sample data that simulates imperfect OCR readings")

        sample_data = [
            {
                'text': "Invoice #12345: Total amount due $1,250.00 due Jan 15 2024",
                'source': "Scan A",
                'confidence': 92
            },
            {
                'text': "INV-12345: Total arnount due $ 1250.00 due January l5 2024",
                'source': "Scan B",
                'confidence': 78
            },
            {
                'text': "lnvoice # 12345: Total amount due $1,25O.00 due Jan 15 2O24",
                'source': "Scan C",
                'confidence': 85
            }
        ]

        st.markdown("**Sample OCR Readings (with common OCR errors):**")
        for sample in sample_data:
            st.markdown(f"- **{sample['source']}** ({sample['confidence']}%): `{sample['text']}`")

        if st.button("🎮 Load and Process Demo Data"):
            # Clear existing data
            st.session_state.corrector = OCRCorrector()

            # Add sample readings
            for sample in sample_data:
                st.session_state.corrector.add_ocr_reading(
                    sample['text'],
                    sample['source'],
                    sample['confidence']
                )

            # Process
            st.session_state.corrector.process_and_correct(similarity_threshold)
            st.session_state.processed = True

            st.success("✅ Demo data loaded and processed!")
            st.rerun()


if __name__ == "__main__":
    main()
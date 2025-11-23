import streamlit as st
import numpy as np
import pandas as pd
import re
from typing import List, Dict, Any
import io
import base64
from PIL import Image
import fitz  # PyMuPDF
import pytesseract
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import DBSCAN
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
import tempfile
import os

# Set page configuration
st.set_page_config(
    page_title="OCR Nova - Intelligent Document Processing",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


class TextSegmenter:
    def __init__(self, mu=4.0, sigma=1.0, gamma=0.4, r=1.0):
        self.mu = mu
        self.sigma = sigma
        self.gamma = gamma
        self.r = r
        self.sentences = []
        self.sentence_words = []

    def preprocess_text(self, text: str) -> None:
        """Preprocess text and split into sentences with word tokenization"""
        self.sentences = []
        self.sentence_words = []

        # Clean text
        clean_text = re.sub(r'\n+', ' ', text)
        clean_text = re.sub(r'\s+', ' ', clean_text)

        # Split into sentences
        sentence_endings = r'[.!?]'
        raw_sentences = re.split(sentence_endings, clean_text)

        for sentence in raw_sentences:
            sentence = sentence.strip()
            if len(sentence) > 5:  # Minimum sentence length
                self.sentences.append(sentence)

                # Tokenize and clean words
                words = []
                for word in sentence.split():
                    clean_word = re.sub(r'[^\w\s]', '', word.lower())
                    if len(clean_word) > 1:  # Minimum word length
                        words.append(clean_word)
                self.sentence_words.append(words)

    def calculate_similarity(self, words1: List[str], words2: List[str]) -> float:
        """Calculate Jaccard similarity between two word lists"""
        if not words1 or not words2:
            return 0.0

        set1 = set(words1)
        set2 = set(words2)

        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))

        return intersection / union if union > 0 else 0.0

    def calculate_segment_density(self, start: int, end: int) -> float:
        """Calculate normalized density for a text segment"""
        if start > end:
            return 0.0

        segment_length = end - start + 1
        if segment_length <= 0:
            return 0.0

        total_similarity = 0.0
        comparisons = 0

        for i in range(start, end + 1):
            for j in range(i, end + 1):
                if i == j:
                    total_similarity += 1.0
                else:
                    similarity = self.calculate_similarity(
                        self.sentence_words[i],
                        self.sentence_words[j]
                    )
                    total_similarity += similarity
                comparisons += 1

        density = total_similarity / comparisons if comparisons > 0 else 0.0
        normalized_density = density / (segment_length ** self.r)

        return normalized_density

    def segment_text(self) -> List[int]:
        """Perform text segmentation using dynamic programming"""
        T = len(self.sentences)
        if T == 0:
            return []
        if T == 1:
            return [-1, 0]

        # Initialize DP arrays
        C = [float('inf')] * T  # Minimum cost
        prev = [-1] * T  # Previous boundary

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

    def get_segmented_text(self, boundaries: List[int]) -> List[str]:
        """Convert boundaries to segmented text"""
        segments = []

        for i in range(len(boundaries) - 1):
            start = boundaries[i] + 1
            end = boundaries[i + 1]

            if start <= end:
                segment = " ".join(self.sentences[start:end + 1])
                segments.append(segment)

        return segments

    def segment(self, text: str) -> List[str]:
        """Main segmentation method"""
        self.preprocess_text(text)
        boundaries = self.segment_text()
        return self.get_segmented_text(boundaries)


class OCRProcessor:
    def __init__(self):
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.pdf', '.tiff', '.bmp']

    def extract_text_from_image(self, image_file) -> Dict[str, Any]:
        """Extract text from image using Tesseract OCR"""
        try:
            # Open image
            image = Image.open(image_file)

            # Perform OCR
            text = pytesseract.image_to_string(image)

            # Get confidence data
            data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
            confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
            avg_confidence = np.mean(confidences) if confidences else 0

            return {
                'text': text.strip(),
                'confidence': avg_confidence,
                'word_count': len(text.split()),
                'character_count': len(text),
                'language': 'eng'  # Default, can be extended
            }
        except Exception as e:
            return {'error': str(e)}

    def extract_text_from_pdf(self, pdf_file) -> Dict[str, Any]:
        """Extract text from PDF file"""
        try:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                tmp_file.write(pdf_file.getvalue())
                tmp_path = tmp_file.name

            # Extract text from PDF
            doc = fitz.open(tmp_path)
            full_text = ""
            page_texts = []
            total_confidence = 0
            page_count = 0

            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                full_text += text + "\n"
                page_texts.append({
                    'page_number': page_num + 1,
                    'text': text,
                    'word_count': len(text.split())
                })
                page_count += 1

            doc.close()

            # Clean up temporary file
            os.unlink(tmp_path)

            return {
                'text': full_text.strip(),
                'confidence': 85.0,  # PDF text extraction is generally reliable
                'word_count': len(full_text.split()),
                'character_count': len(full_text),
                'page_count': page_count,
                'pages': page_texts
            }
        except Exception as e:
            return {'error': str(e)}


class OCRNova:
    def __init__(self):
        self.segmenter = TextSegmenter()
        self.ocr_processor = OCRProcessor()
        self.ocr_results = []
        self.clustered_data = {}

    def add_ocr_result(self, text: str, source: str = "unknown", confidence: float = 1.0,
                       file_type: str = "image", metadata: Dict = None):
        """Add OCR result with metadata"""
        self.ocr_results.append({
            'text': text,
            'source': source,
            'confidence': confidence,
            'file_type': file_type,
            'metadata': metadata or {},
            'timestamp': len(self.ocr_results),
            'id': f"doc_{len(self.ocr_results)}_{hash(text) % 10000:04d}"
        })

    def process_uploaded_file(self, uploaded_file) -> Dict[str, Any]:
        """Process uploaded file and extract text"""
        file_type = uploaded_file.type
        file_name = uploaded_file.name

        if file_type.startswith('image/'):
            result = self.ocr_processor.extract_text_from_image(uploaded_file)
            result['file_type'] = 'image'
        elif file_type == 'application/pdf':
            result = self.ocr_processor.extract_text_from_pdf(uploaded_file)
            result['file_type'] = 'pdf'
        else:
            return {'error': f'Unsupported file type: {file_type}'}

        result['file_name'] = file_name
        return result

    def cluster_similar_information(self, similarity_threshold: float = 0.3) -> Dict[str, Any]:
        """Cluster similar information across all OCR results"""
        if not self.ocr_results:
            return {}

        # Extract text from all OCR results
        all_texts = [result['text'] for result in self.ocr_results]

        # Use TF-IDF for text vectorization
        vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.9
        )

        try:
            tfidf_matrix = vectorizer.fit_transform(all_texts)

            # Use DBSCAN for clustering
            clustering = DBSCAN(
                eps=similarity_threshold,
                min_samples=1,
                metric='cosine'
            ).fit(tfidf_matrix)

            # Organize results by cluster
            clusters = {}
            for i, label in enumerate(clustering.labels_):
                if label not in clusters:
                    clusters[label] = []

                clusters[label].append({
                    'id': self.ocr_results[i]['id'],
                    'text': self.ocr_results[i]['text'],
                    'source': self.ocr_results[i]['source'],
                    'confidence': self.ocr_results[i]['confidence'],
                    'file_type': self.ocr_results[i]['file_type'],
                    'metadata': self.ocr_results[i]['metadata'],
                    'cluster_id': label
                })

            self.clustered_data = clusters
            return clusters

        except Exception as e:
            st.error(f"Clustering error: {e}")
            # Fallback: group by simple text similarity
            return self._fallback_clustering()

    def _fallback_clustering(self) -> Dict[str, Any]:
        """Fallback clustering using simple text similarity"""
        clusters = {}
        current_cluster = 0

        for i, result in enumerate(self.ocr_results):
            if i == 0:
                clusters[current_cluster] = [result]
                continue

            # Simple similarity check
            text1 = result['text'].lower()
            added_to_cluster = False

            for cluster_id, cluster_results in clusters.items():
                cluster_text = cluster_results[0]['text'].lower()

                # Simple word overlap similarity
                words1 = set(text1.split())
                words2 = set(cluster_text.split())

                similarity = len(words1.intersection(words2)) / len(words1.union(words2)) if words1.union(words2) else 0

                if similarity > 0.3:
                    clusters[cluster_id].append(result)
                    added_to_cluster = True
                    break

            if not added_to_cluster:
                current_cluster += 1
                clusters[current_cluster] = [result]

        return clusters

    def get_consolidated_output(self) -> str:
        """Generate consolidated output from clustered data"""
        if not self.clustered_data:
            return "No data to consolidate"

        consolidated = "OCR Nova - Consolidated Results\n"
        consolidated += "=" * 50 + "\n\n"

        for cluster_id, results in self.clustered_data.items():
            consolidated += f"📁 Cluster {cluster_id} ({len(results)} documents):\n"
            consolidated += "-" * 50 + "\n"

            # Use the highest confidence result as representative
            best_result = max(results, key=lambda x: x['confidence'])
            consolidated += f"🏆 Best Version: {best_result['text']}\n"
            consolidated += f"📊 Confidence: {best_result['confidence']:.1f}%\n"
            consolidated += f"📎 Sources: {', '.join(set(r['source'] for r in results))}\n\n"

            # Show all variations
            consolidated += "All variations in this cluster:\n"
            for i, result in enumerate(results):
                consolidated += f"  {i + 1}. 📄 [{result['source']}] {result['text'][:100]}"
                if len(result['text']) > 100:
                    consolidated += "..."
                consolidated += f" (Confidence: {result['confidence']:.1f}%)\n"
            consolidated += "\n"

        return consolidated

    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about processed documents"""
        if not self.ocr_results:
            return {}

        total_docs = len(self.ocr_results)
        total_words = sum(len(result['text'].split()) for result in self.ocr_results)
        total_chars = sum(len(result['text']) for result in self.ocr_results)
        avg_confidence = np.mean([result['confidence'] for result in self.ocr_results])

        file_types = Counter(result['file_type'] for result in self.ocr_results)
        clusters_count = len(self.clustered_data) if self.clustered_data else 0

        return {
            'total_documents': total_docs,
            'total_words': total_words,
            'total_characters': total_chars,
            'average_confidence': avg_confidence,
            'file_types': dict(file_types),
            'clusters_count': clusters_count
        }


# Initialize session state
if 'ocr_nova' not in st.session_state:
    st.session_state.ocr_nova = OCRNova()
if 'processed_files' not in st.session_state:
    st.session_state.processed_files = []
if 'clusters' not in st.session_state:
    st.session_state.clusters = {}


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
    .stats-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .cluster-card {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
    }
    </style>
    """, unsafe_allow_html=True)

    # Header
    st.markdown('<h1 class="main-header">🔍 OCR Nova - Intelligent Document Processing</h1>', unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")

        st.subheader("OCR Settings")
        ocr_language = st.selectbox("OCR Language", ["eng", "fra", "deu", "spa", "ita"], index=0)

        st.subheader("Segmentation Parameters")
        mu = st.slider("μ (Target Length)", 2.0, 10.0, 4.0, 0.1)
        sigma = st.slider("σ (Length Deviation)", 0.1, 5.0, 1.0, 0.1)
        gamma = st.slider("γ (Length Weight)", 0.0, 1.0, 0.4, 0.05)
        r_param = st.slider("r (Density Power)", 0.1, 3.0, 1.0, 0.1)

        st.subheader("Clustering Settings")
        similarity_threshold = st.slider("Similarity Threshold", 0.1, 0.9, 0.3, 0.05)

        # Update segmenter parameters
        st.session_state.ocr_nova.segmenter.mu = mu
        st.session_state.ocr_nova.segmenter.sigma = sigma
        st.session_state.ocr_nova.segmenter.gamma = gamma
        st.session_state.ocr_nova.segmenter.r = r_param

        st.markdown("---")
        st.info("""
        **How to use:**
        1. Upload documents (images/PDFs)
        2. Process files with OCR
        3. Cluster similar information
        4. View consolidated results
        """)

    # Main content area
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("📤 Document Upload")

        # File uploader
        uploaded_files = st.file_uploader(
            "Upload documents for OCR processing",
            type=['jpg', 'jpeg', 'png', 'pdf', 'tiff', 'bmp'],
            accept_multiple_files=True,
            help="Supported formats: JPG, PNG, PDF, TIFF, BMP"
        )

        if uploaded_files:
            st.success(f"📁 {len(uploaded_files)} file(s) ready for processing")

            # Process files button
            if st.button("🚀 Process Files with OCR", type="primary"):
                with st.spinner("Processing documents with OCR..."):
                    for uploaded_file in uploaded_files:
                        if uploaded_file.name not in [f['name'] for f in st.session_state.processed_files]:
                            # Process file
                            result = st.session_state.ocr_nova.process_uploaded_file(uploaded_file)

                            if 'error' not in result:
                                # Add to OCR Nova
                                st.session_state.ocr_nova.add_ocr_result(
                                    text=result['text'],
                                    source=uploaded_file.name,
                                    confidence=result['confidence'],
                                    file_type=result['file_type'],
                                    metadata={
                                        'word_count': result.get('word_count', 0),
                                        'character_count': result.get('character_count', 0),
                                        'page_count': result.get('page_count', 1)
                                    }
                                )

                                # Track processed files
                                st.session_state.processed_files.append({
                                    'name': uploaded_file.name,
                                    'type': uploaded_file.type,
                                    'size': uploaded_file.size,
                                    'confidence': result['confidence']
                                })

                    st.success("✅ All files processed successfully!")

    with col2:
        st.header("📊 Statistics")

        stats = st.session_state.ocr_nova.get_statistics()
        if stats:
            st.metric("Total Documents", stats['total_documents'])
            st.metric("Total Words", stats['total_words'])
            st.metric("Average Confidence", f"{stats['average_confidence']:.1f}%")
            st.metric("Clusters Found", stats.get('clusters_count', 0))

            # File type distribution
            if stats['file_types']:
                st.subheader("File Types")
                for file_type, count in stats['file_types'].items():
                    st.write(f"{file_type.upper()}: {count}")
        else:
            st.info("No documents processed yet")

    # Processed files section
    if st.session_state.processed_files:
        st.header("📋 Processed Documents")

        # Display processed files in a table
        files_df = pd.DataFrame(st.session_state.processed_files)
        st.dataframe(files_df, use_container_width=True)

        # Clustering section
        col1, col2 = st.columns([3, 1])

        with col2:
            if st.button("🔍 Cluster Similar Information", type="primary"):
                with st.spinner("Clustering similar information..."):
                    st.session_state.clusters = st.session_state.ocr_nova.cluster_similar_information(
                        similarity_threshold=similarity_threshold
                    )
                    st.success(f"✅ Created {len(st.session_state.clusters)} clusters!")

        with col1:
            if st.session_state.clusters:
                st.header("📂 Clustered Results")

                # Display clusters
                for cluster_id, documents in st.session_state.clusters.items():
                    with st.expander(f"Cluster {cluster_id} - {len(documents)} documents", expanded=True):
                        # Best document in cluster
                        best_doc = max(documents, key=lambda x: x['confidence'])
                        st.markdown(f"**Best Version (Confidence: {best_doc['confidence']:.1f}%):**")
                        st.info(best_doc['text'])

                        # All documents in cluster
                        st.markdown("**All Documents:**")
                        for doc in documents:
                            col1, col2 = st.columns([3, 1])
                            with col1:
                                st.write(f"📄 {doc['source']}: {doc['text'][:150]}...")
                            with col2:
                                st.write(f"Confidence: {doc['confidence']:.1f}%")

                        st.markdown("---")

                # Consolidated output
                st.header("🎯 Consolidated Output")
                consolidated_text = st.session_state.ocr_nova.get_consolidated_output()
                st.text_area("Consolidated Results", consolidated_text, height=300)

                # Download button for consolidated results
                st.download_button(
                    label="📥 Download Consolidated Results",
                    data=consolidated_text,
                    file_name="ocr_nova_consolidated_results.txt",
                    mime="text/plain"
                )

                # Visualization
                st.header("📈 Cluster Visualization")

                # Prepare data for visualization
                cluster_sizes = [len(docs) for docs in st.session_state.clusters.values()]
                cluster_ids = list(st.session_state.clusters.keys())

                # Create bar chart
                fig = go.Figure(data=[
                    go.Bar(
                        x=cluster_ids,
                        y=cluster_sizes,
                        marker_color='lightblue',
                        text=cluster_sizes,
                        textposition='auto',
                    )
                ])

                fig.update_layout(
                    title="Cluster Sizes",
                    xaxis_title="Cluster ID",
                    yaxis_title="Number of Documents",
                    showlegend=False
                )

                st.plotly_chart(fig, use_container_width=True)

    # Sample data for demonstration
    with st.expander("🎯 Quick Demo with Sample Data"):
        st.info("Try OCR Nova with sample text to see how it works!")

        sample_text = st.text_area(
            "Sample OCR Results (one per line):",
            """Invoice #12345: Total amount due $1,250.00 due Jan 15 2024
INV-12345: Payment of $1250.00 required by January 15 2024
Receipt: Customer John Smith purchased 3 items totaling $89.99
Sales Slip: J Smith bought 3 products for $89.99 today
Meeting notes: Project deadline extended to March 30 2024
Team memo: Deadline moved to March 30 2024 for final delivery"""
        )

        if st.button("Process Sample Data"):
            # Clear existing data
            st.session_state.ocr_nova.ocr_results = []
            st.session_state.processed_files = []

            # Add sample data
            lines = sample_text.strip().split('\n')
            for i, line in enumerate(lines):
                if ':' in line:
                    source, text = line.split(':', 1)
                    source = source.strip()
                    text = text.strip()
                else:
                    source = f"Sample Doc {i + 1}"
                    text = line.strip()

                st.session_state.ocr_nova.add_ocr_result(
                    text=text,
                    source=source,
                    confidence=95.0,
                    file_type="text",
                    metadata={'sample': True}
                )
                st.session_state.processed_files.append({
                    'name': source,
                    'type': 'text/sample',
                    'size': len(text),
                    'confidence': 95.0
                })

            # Auto-cluster
            st.session_state.clusters = st.session_state.ocr_nova.cluster_similar_information()
            st.success("Sample data processed and clustered!")
            st.rerun()


if __name__ == "__main__":
    main()
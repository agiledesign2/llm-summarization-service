from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class FallbackSummarizer:
    def __init__(self):
        self.vectorizer = TfidfVectorizer()

    def summarize(self, text: str, max_tokens: int = 100) -> str:
        sentences = self._split_into_sentences(text)
        if len(sentences) == 0:
            return ""

        tfidf_matrix = self.vectorizer.fit_transform(sentences)
        sentence_scores = cosine_similarity(tfidf_matrix)

        ranked_sentences = self._rank_sentences(sentence_scores)
        summary = self._generate_summary(ranked_sentences, sentences, max_tokens)

        return summary

    def _split_into_sentences(self, text: str) -> List[str]:
        return text.split('. ')

    def _rank_sentences(self, scores: np.ndarray) -> List[int]:
        return np.argsort(scores.sum(axis=1))[::-1]

    def _generate_summary(self, ranked_indices: List[int], sentences: List[str], max_tokens: int) -> str:
        summary = []
        token_count = 0

        for index in ranked_indices:
            sentence = sentences[index]
            sentence_tokens = len(sentence.split())

            if token_count + sentence_tokens > max_tokens:
                break

            summary.append(sentence)
            token_count += sentence_tokens

        return ' '.join(summary)
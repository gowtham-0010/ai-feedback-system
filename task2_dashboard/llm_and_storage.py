# ============================================================================
# LLM & STORAGE HANDLER FOR TASK 2 DASHBOARD
# Fynd AI Intern Take-Home Assessment
# ============================================================================
# This module provides:
# 1. AI Simulation Layer - Deterministic, offline AI responses
# 2. Data Storage - Shared persistent JSON store
# ============================================================================

import json
import os
from typing import Dict, List, Optional
from datetime import datetime
from collections import Counter


# ============================================================================
# PART 1: AI SIMULATION LAYER (OFFLINE, DETERMINISTIC)
# ============================================================================

class AISimulationLayer:
    """
    Offline AI Simulation Layer for Task 2.

    This class generates deterministic AI responses without requiring
    any external LLM APIs, API keys, or network calls.

    The simulator provides three types of outputs:
    1. User-facing response (empathetic, sentiment-aware)
    2. Admin summary (concise description of the review)
    3. Admin recommended action (actionable suggestion)

    All outputs are based on keyword analysis and rating information,
    making them fully reproducible and offline-compatible.
    """

    POSITIVE_KEYWORDS = {
        "amazing": 0.95, "excellent": 0.95, "fantastic": 0.95,
        "wonderful": 0.95, "great": 0.85, "good": 0.80, "nice": 0.75,
        "love": 0.90, "perfect": 0.95, "delicious": 0.85,
        "best": 0.90, "enjoy": 0.80, "recommend": 0.75,
        "happy": 0.85, "satisfied": 0.80, "clean": 0.70,
        "friendly": 0.80, "professional": 0.75, "quality": 0.80,
    }

    NEGATIVE_KEYWORDS = {
        "terrible": -0.95, "horrible": -0.95, "awful": -0.95,
        "worst": -0.95, "bad": -0.80, "poor": -0.80, "mediocre": -0.75,
        "disappointing": -0.80, "cold": -0.70, "slow": -0.70,
        "rude": -0.85, "dirty": -0.90, "expensive": -0.60,
        "overpriced": -0.75, "waste": -0.85, "never": -0.80,
        "avoid": -0.85, "disgusting": -0.95, "inedible": -0.90,
    }

    def __init__(self) -> None:
        """Initialize the AI simulation layer (no parameters needed)."""
        pass

    def _analyze_sentiment(self, text: str) -> float:
        """
        Analyze sentiment using keyword matching.
        Returns score in range [-1.0, 1.0].
        """
        text_lower = text.lower()
        scores: List[float] = []

        for keyword, score in self.POSITIVE_KEYWORDS.items():
            if keyword in text_lower:
                scores.append(score)

        for keyword, score in self.NEGATIVE_KEYWORDS.items():
            if keyword in text_lower:
                scores.append(score)

        if not scores:
            return 0.0

        return float(sum(scores) / len(scores))

    def _classify_sentiment(self, score: float) -> str:
        """Classify sentiment as positive, negative, or mixed."""
        if score >= 0.5:
            return "positive"
        if score <= -0.5:
            return "negative"
        return "mixed"

    def generate_user_response(self, rating: int, review: str) -> str:
        """
        Generate a user-facing AI response.

        This response is shown immediately after the user submits feedback.
        It is polite, empathetic, and sentiment-aware.
        """
        sentiment = self._analyze_sentiment(review)
        sentiment_class = self._classify_sentiment(sentiment)

        if rating >= 4:
            if sentiment_class == "positive":
                return (
                    f"Thank you for the wonderful feedback! We're thrilled you had a "
                    f"great experience and will continue striving for excellence. "
                    f"We'd love to see you again soon!"
                )
            else:
                return (
                    f"Thank you for your feedback! We appreciate you taking the time to "
                    f"share your thoughts, and we're glad some aspects resonated with you. "
                    f"We'll keep improving!"
                )

        elif rating == 3:
            if sentiment_class == "positive":
                return (
                    f"Thank you for the honest feedback! We're glad you had some positive "
                    f"experiences and appreciate your suggestions for improvement. "
                    f"We'll work on those areas!"
                )
            else:
                return (
                    f"Thank you for taking the time to share your feedback. We hear your "
                    f"concerns and are actively working to improve. We'd appreciate another "
                    f"chance to serve you better!"
                )

        else:  # rating <= 2
            return (
                f"We're truly sorry to hear about your experience. Your feedback is invaluable "
                f"to us, and we take it seriously. Our team is committed to addressing your "
                f"concerns. Please reach out if we can help make things right."
            )

    def generate_summary(self, rating: int, review: str) -> str:
        """
        Generate a concise summary for admin view.

        Returns a short, one-line summary of the review content.
        """
        text_lower = review.lower()
        words = review.split()

        if len(words) > 20:
            summary_preview = " ".join(words[:15]) + "..."
        else:
            summary_preview = review

        sentiment = self._analyze_sentiment(review)
        sentiment_class = self._classify_sentiment(sentiment)

        if rating >= 4:
            sentiment_label = "Positive"
        elif rating == 3:
            sentiment_label = "Neutral"
        else:
            sentiment_label = "Negative"

        return f"[{sentiment_label}] {summary_preview[:60]}"

    def generate_recommended_action(self, rating: int, review: str) -> str:
        """
        Generate a specific, actionable recommendation for the admin.

        Returns a single actionable suggestion based on rating and review content.
        """
        text_lower = review.lower()

        if rating <= 1:
            if "service" in text_lower or "staff" in text_lower or "rude" in text_lower:
                return "Follow up immediately with customer, investigate service issues"
            elif "quality" in text_lower or "cold" in text_lower or "food" in text_lower:
                return "Review food quality and preparation procedures"
            else:
                return "Contact customer personally and offer resolution"

        elif rating == 2:
            if "service" in text_lower or "slow" in text_lower or "wait" in text_lower:
                return "Optimize service speed and staff training"
            elif "price" in text_lower or "expensive" in text_lower or "overpriced" in text_lower:
                return "Review pricing strategy with management"
            else:
                return "Identify and address primary pain point"

        elif rating == 3:
            if "but" in text_lower or "however" in text_lower:
                return "Address specific improvement areas mentioned"
            elif "service" in text_lower:
                return "Enhance service consistency and speed"
            else:
                return "Solicit detailed feedback for improvement areas"

        elif rating == 4:
            if "price" in text_lower or "expensive" in text_lower:
                return "Maintain quality while reviewing value perception"
            else:
                return "Maintain current standards and gather testimonial"

        else:  # rating == 5
            return "Request customer for testimonial or referral opportunity"


# ============================================================================
# PART 2: DATA STORAGE HANDLER (SHARED PERSISTENT JSON)
# ============================================================================

class DataStore:
    """
    Persistent JSON-based data store for all feedback submissions.

    This class handles:
    - Reading/writing feedback to a shared JSON file
    - Generating IDs and timestamps
    - Providing analytics across all submissions
    - Ensuring data consistency and safe file operations

    The file path is: task2_dashboard/data/feedback_store.json
    Both User and Admin dashboards use this same file as single source of truth.
    """

    def __init__(self, filepath: str = "task2_dashboard/data/feedback_store.json") -> None:
        """
        Initialize the data store.

        Args:
            filepath: Path to the shared JSON storage file
        """
        self.filepath = filepath
        self._ensure_directory_exists()
        self._ensure_file_exists()

    def _ensure_directory_exists(self) -> None:
        """Create directory structure if it doesn't exist."""
        directory = os.path.dirname(self.filepath)
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)

    def _ensure_file_exists(self) -> None:
        """Create JSON file with empty list if it doesn't exist."""
        if not os.path.exists(self.filepath):
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump([], f, indent=2)

    def add_submission(
        self,
        rating: int,
        review: str,
        ai_response: str,
        ai_summary: str,
        ai_action: str,
    ) -> Dict:
        """
        Add a new submission to the store.

        Args:
            rating: Star rating (1-5)
            review: Customer review text
            ai_response: AI-generated response for user
            ai_summary: AI-generated summary for admin
            ai_action: AI-recommended action for admin

        Returns:
            Created submission dict with ID and timestamp
        """
        submissions = self.get_all_submissions()
        new_id = max([s.get("id", 0) for s in submissions], default=0) + 1

        submission = {
            "id": new_id,
            "rating": int(rating),
            "review": str(review),
            "ai_response": str(ai_response),
            "ai_summary": str(ai_summary),
            "ai_action": str(ai_action),
            "timestamp": datetime.now().isoformat(),
            "status": "new",
        }

        submissions.append(submission)
        self._save_submissions(submissions)
        return submission

    def get_all_submissions(self) -> List[Dict]:
        """
        Get all submissions from the shared store.

        Returns:
            List of all submission dicts, or empty list if file is empty/corrupted
        """
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if not content:
                    return []
                return json.loads(content)
        except (json.JSONDecodeError, FileNotFoundError):
            return []

    def get_submission_by_id(self, submission_id: int) -> Optional[Dict]:
        """
        Get a specific submission by ID.

        Args:
            submission_id: The ID of the submission

        Returns:
            Submission dict if found, None otherwise
        """
        submissions = self.get_all_submissions()
        for sub in submissions:
            if sub.get("id") == submission_id:
                return sub
        return None

    def update_submission_status(self, submission_id: int, status: str) -> bool:
        """
        Update the status of a submission.

        Args:
            submission_id: The ID of the submission
            status: New status ("new", "reviewed", "resolved", etc.)

        Returns:
            True if update succeeded, False otherwise
        """
        submissions = self.get_all_submissions()
        for sub in submissions:
            if sub.get("id") == submission_id:
                sub["status"] = str(status)
                sub["updated_at"] = datetime.now().isoformat()
                self._save_submissions(submissions)
                return True
        return False

    def get_analytics(self) -> Dict:
        """
        Get analytics summary across all submissions.

        Returns:
            Dict with total count, average rating, distribution, new count
        """
        submissions = self.get_all_submissions()

        if not submissions:
            return {
                "total": 0,
                "avg_rating": 0.0,
                "rating_distribution": {1: 0, 2: 0, 3: 0, 4: 0, 5: 0},
                "new_count": 0,
                "reviewed_count": 0,
                "resolved_count": 0,
            }

        ratings = [s.get("rating", 3) for s in submissions]
        statuses = [s.get("status", "new") for s in submissions]

        distribution = {i: 0 for i in range(1, 6)}
        for rating in ratings:
            if 1 <= rating <= 5:
                distribution[rating] += 1

        avg_rating = sum(ratings) / len(ratings) if ratings else 0.0

        return {
            "total": len(submissions),
            "avg_rating": float(round(avg_rating, 2)),
            "rating_distribution": distribution,
            "new_count": sum(1 for s in statuses if s == "new"),
            "reviewed_count": sum(1 for s in statuses if s == "reviewed"),
            "resolved_count": sum(1 for s in statuses if s == "resolved"),
        }

    def _save_submissions(self, submissions: List[Dict]) -> None:
        """
        Save submissions to the shared JSON file.

        Args:
            submissions: List of submission dicts to save
        """
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(submissions, f, indent=2, ensure_ascii=False)

    def clear_all(self) -> None:
        """Clear all submissions from store (for testing/reset purposes)."""
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump([], f, indent=2)
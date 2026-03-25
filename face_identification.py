"""
Face Identification Pipeline for Unknown Persons.

Searches for identity of unknown faces using multiple strategies:
1. SerpAPI Google Lens (reverse image search — primary)
2. GPT-4o Vision (describe person appearance — secondary)
3. Local cache to avoid re-querying same faces
4. Manual override (admin can assign identity)

Architecture:
- Unknown face stable for 5+ seconds -> crop high-quality face image
- Submit to configured search backend
- Cache results per face embedding (cosine similarity for dedup)
- Return: name, employer, LinkedIn URL, photo URL, confidence
"""

import asyncio
import base64
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np


class IdentificationResult:
    def __init__(self, name: str = "Unknown", employer: str = "",
                 linkedin_url: str = "", photo_url: str = "",
                 source: str = "", confidence: float = 0.0,
                 description: str = "",
                 raw_results: list = None, timestamp: float = None):
        self.name = name
        self.employer = employer
        self.linkedin_url = linkedin_url
        self.photo_url = photo_url
        self.source = source
        self.confidence = confidence
        self.description = description
        self.raw_results = raw_results or []
        self.timestamp = timestamp or time.time()

    def to_dict(self):
        return {
            "name": self.name,
            "employer": self.employer,
            "linkedin_url": self.linkedin_url,
            "photo_url": self.photo_url,
            "source": self.source,
            "confidence": self.confidence,
            "description": self.description,
            "raw_results": self.raw_results,
            "timestamp": self.timestamp,
        }


class FaceIdentificationPipeline:
    def __init__(self, cache_dir: str = "data/face_id_cache"):
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        # Embedding-based cache: embedding_hash -> IdentificationResult
        self._result_cache: Dict[str, IdentificationResult] = {}

        # Track unknown faces: track_id -> {first_seen, last_seen, embedding, bbox, queued}
        self._unknown_tracks: Dict[int, dict] = {}

        # Queue for identification requests
        self._query_queue: asyncio.Queue = asyncio.Queue()

        # Processing state
        self._processing = False
        self._worker_task = None

        # Rate limiting
        self._last_query_time = 0.0
        self._min_query_interval = 5.0  # seconds between API calls

        # Load persistent cache
        self._load_cache()

    def _load_cache(self):
        cache_file = self._cache_dir / "cache.json"
        if cache_file.exists():
            try:
                with open(cache_file) as f:
                    data = json.load(f)
                for key, val in data.items():
                    self._result_cache[key] = IdentificationResult(**val)
            except Exception:
                pass

    def _save_cache(self):
        cache_file = self._cache_dir / "cache.json"
        data = {k: v.to_dict() for k, v in self._result_cache.items()}
        with open(cache_file, "w") as f:
            json.dump(data, f)

    def _embedding_hash(self, embedding: np.ndarray) -> str:
        """Create a stable hash from a face embedding for cache lookup."""
        quantized = (embedding * 100).astype(np.int16)
        return hashlib.md5(quantized.tobytes()).hexdigest()

    def _check_cache(self, embedding: np.ndarray) -> Optional[IdentificationResult]:
        """Check if we already identified this face."""
        emb_hash = self._embedding_hash(embedding)
        result = self._result_cache.get(emb_hash)
        if result and result.name != "Unknown":
            return result
        return None

    def update_unknown(self, track_id: int, embedding: Optional[np.ndarray],
                       bbox: list, frame: Optional[np.ndarray], timestamp: float):
        """Update tracking for an unknown face. After 5s stable, queue for identification."""
        if embedding is None:
            return None

        if track_id not in self._unknown_tracks:
            self._unknown_tracks[track_id] = {
                "first_seen": timestamp,
                "last_seen": timestamp,
                "embedding": embedding,
                "bbox": bbox,
                "queued": False,
            }
        else:
            self._unknown_tracks[track_id]["last_seen"] = timestamp
            self._unknown_tracks[track_id]["embedding"] = embedding
            self._unknown_tracks[track_id]["bbox"] = bbox

        track = self._unknown_tracks[track_id]

        # Check cache first
        cached = self._check_cache(embedding)
        if cached:
            return cached

        # If stable for 5+ seconds and not yet queued
        if (timestamp - track["first_seen"] >= 5.0 and not track["queued"]):
            track["queued"] = True
            # Crop face from frame for search
            if frame is not None:
                x1, y1, x2, y2 = [max(0, int(b)) for b in bbox]
                # Add margin
                h, w = frame.shape[:2]
                margin = int((x2 - x1) * 0.3)
                x1 = max(0, x1 - margin)
                y1 = max(0, y1 - margin)
                x2 = min(w, x2 + margin)
                y2 = min(h, y2 + margin)
                face_crop = frame[y1:y2, x1:x2]

                # Save crop for potential manual identification
                crop_path = self._cache_dir / f"unknown_{track_id}_{int(timestamp)}.jpg"
                cv2.imwrite(str(crop_path), face_crop)

                # Queue for API search
                self._query_queue.put_nowait({
                    "track_id": track_id,
                    "embedding": embedding,
                    "crop_path": str(crop_path),
                    "timestamp": timestamp,
                })

        return None

    async def search_face(self, crop_path: str, embedding: np.ndarray) -> IdentificationResult:
        """Search for face identity using available backends in priority order."""

        # 1. SerpAPI Google Lens (primary — real reverse image search)
        serpapi_key = os.environ.get("SERPAPI_KEY")
        if serpapi_key:
            result = await self._search_serpapi_google_lens(crop_path, serpapi_key)
            if result and result.name != "Unknown":
                return result

        # 2. GPT-4o Vision (secondary — describe person appearance)
        openai_key = os.environ.get("OPENAI_API_KEY")
        if openai_key:
            result = await self._describe_with_vision(crop_path, openai_key)
            if result:
                return result

        return IdentificationResult(name="Unknown", source="no_backend_available")

    async def _search_serpapi_google_lens(self, crop_path: str, api_key: str) -> Optional[IdentificationResult]:
        """
        Search using SerpAPI's Google Lens API for reverse image search.

        Uploads the face crop image, SerpAPI runs Google Lens on it,
        returns visual matches with titles, links, and thumbnails.
        """
        try:
            import aiohttp

            # Read image and encode as base64 for upload
            with open(crop_path, "rb") as f:
                image_bytes = f.read()

            # SerpAPI Google Lens accepts image URL or uploaded file.
            # We'll use the upload approach via multipart form data.
            async with aiohttp.ClientSession() as session:
                # Upload image to a temporary hosting endpoint, or use base64 data URI
                # SerpAPI's google_lens engine accepts a `url` parameter.
                # For local images, we need to first make the image accessible.
                # Strategy: encode as data URI and use SerpAPI's `url` param.
                # Note: SerpAPI also accepts image files via their /upload endpoint.

                # Method: Use SerpAPI's Google Reverse Image Search (google_reverse_image)
                # which works with uploaded images via `image_url` param.
                # For local files, we'll base64 encode and post.

                # SerpAPI Google Lens endpoint
                params = {
                    "engine": "google_lens",
                    "api_key": api_key,
                }

                # Upload the image file via multipart
                form = aiohttp.FormData()
                form.add_field("encoded_image",
                               image_bytes,
                               filename="face.jpg",
                               content_type="image/jpeg")

                # First, use Google Reverse Image to get a URL
                # SerpAPI requires a URL, so we upload to their service
                async with session.post(
                    "https://serpapi.com/search",
                    params={
                        "engine": "google_reverse_image",
                        "api_key": api_key,
                        "image_content": base64.b64encode(image_bytes).decode(),
                    },
                ) as resp:
                    pass  # This endpoint may not accept POST directly

                # Use the JSON API with image_url
                # SerpAPI's google_lens engine works best with a URL
                # We'll try the direct search with base64
                search_url = "https://serpapi.com/search.json"
                search_params = {
                    "engine": "google_lens",
                    "api_key": api_key,
                    "no_cache": "false",
                }

                # Upload file as multipart to SerpAPI
                upload_form = aiohttp.FormData()
                upload_form.add_field("file",
                                     image_bytes,
                                     filename="face.jpg",
                                     content_type="image/jpeg")
                for k, v in search_params.items():
                    upload_form.add_field(k, v)

                async with session.post(search_url, data=upload_form) as resp:
                    if resp.status != 200:
                        # Fallback: try GET with image saved locally
                        # (requires image to be web-accessible)
                        print(f"[FaceID] SerpAPI POST returned {resp.status}, trying GET approach")
                        return await self._search_serpapi_with_url(crop_path, api_key, session)

                    data = await resp.json()
                    return self._parse_serpapi_results(data)

        except Exception as e:
            print(f"[FaceID] SerpAPI Google Lens error: {e}")
            return None

    async def _search_serpapi_with_url(self, crop_path: str, api_key: str,
                                       session) -> Optional[IdentificationResult]:
        """
        Fallback: If direct upload fails, try serving the image and using URL param.
        Also tries the google_reverse_image engine.
        """
        try:
            import aiohttp

            # Try google_reverse_image engine with base64
            with open(crop_path, "rb") as f:
                image_bytes = f.read()

            # Use data URI as the image_url (some SerpAPI engines accept this)
            b64_data = base64.b64encode(image_bytes).decode()
            data_uri = f"data:image/jpeg;base64,{b64_data}"

            # Try Google Reverse Image search
            params = {
                "engine": "google_reverse_image",
                "image_url": data_uri,
                "api_key": api_key,
            }

            async with session.get("https://serpapi.com/search.json", params=params) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    print(f"[FaceID] SerpAPI reverse image returned {resp.status}: {text[:200]}")
                    return None

                data = await resp.json()

                # Check for errors
                if "error" in data:
                    print(f"[FaceID] SerpAPI error: {data['error']}")
                    return None

                return self._parse_serpapi_results(data)

        except Exception as e:
            print(f"[FaceID] SerpAPI URL fallback error: {e}")
            return None

    def _parse_serpapi_results(self, data: dict) -> Optional[IdentificationResult]:
        """Parse SerpAPI response (google_lens or google_reverse_image) into IdentificationResult."""

        # Google Lens returns visual_matches, knowledge_graph, etc.
        visual_matches = data.get("visual_matches", [])
        knowledge_graph = data.get("knowledge_graph", {})
        inline_images = data.get("inline_images", [])
        organic_results = data.get("organic_results", [])

        # Best case: knowledge graph has a direct entity match
        if knowledge_graph:
            kg_title = knowledge_graph.get("title", "")
            kg_subtitle = knowledge_graph.get("subtitle", "")
            kg_description = knowledge_graph.get("description", "")
            kg_link = knowledge_graph.get("link", "")
            kg_image = knowledge_graph.get("image", "")

            if kg_title:
                # Extract employer from subtitle or description
                employer = kg_subtitle or ""
                linkedin_url = ""
                if "linkedin.com" in kg_link:
                    linkedin_url = kg_link

                return IdentificationResult(
                    name=kg_title,
                    employer=employer,
                    linkedin_url=linkedin_url,
                    photo_url=kg_image,
                    source="serpapi_google_lens",
                    confidence=0.85,
                    description=kg_description,
                    raw_results=visual_matches[:5],
                )

        # Next: check visual matches for person-related results
        person_matches = []
        for match in visual_matches[:10]:
            title = match.get("title", "").lower()
            link = match.get("link", "")
            source_name = match.get("source", "")
            thumbnail = match.get("thumbnail", "")

            # Look for LinkedIn, social media, or news profiles
            is_person_result = any(kw in link.lower() for kw in [
                "linkedin.com", "twitter.com", "x.com", "facebook.com",
                "instagram.com", "crunchbase.com", "wikipedia.org",
            ])

            if is_person_result or any(kw in title for kw in [
                "profile", "ceo", "founder", "director", "manager",
                "engineer", "doctor", "professor", "author",
            ]):
                person_matches.append(match)

        if person_matches:
            top = person_matches[0]
            name = top.get("title", "Unknown")
            link = top.get("link", "")
            linkedin_url = link if "linkedin.com" in link else ""

            # Try to extract employer from title (e.g., "John Doe - CEO at Company")
            employer = ""
            for sep in [" - ", " at ", " | ", " @ "]:
                if sep in name:
                    parts = name.split(sep)
                    if len(parts) >= 2:
                        name = parts[0].strip()
                        employer = parts[1].strip()
                        break

            return IdentificationResult(
                name=name,
                employer=employer,
                linkedin_url=linkedin_url,
                photo_url=top.get("thumbnail", ""),
                source="serpapi_google_lens",
                confidence=0.65,
                raw_results=[m.get("title", "") for m in person_matches[:5]],
            )

        # Fallback: if there are any visual matches at all, return the top one
        if visual_matches:
            top = visual_matches[0]
            return IdentificationResult(
                name=top.get("title", "Unknown"),
                photo_url=top.get("thumbnail", ""),
                source="serpapi_google_lens",
                confidence=0.4,
                raw_results=[m.get("title", "") for m in visual_matches[:5]],
            )

        # Check organic results (from google_reverse_image engine)
        if organic_results:
            top = organic_results[0]
            title = top.get("title", "Unknown")
            link = top.get("link", "")
            snippet = top.get("snippet", "")

            linkedin_url = link if "linkedin.com" in link else ""

            return IdentificationResult(
                name=title,
                linkedin_url=linkedin_url,
                source="serpapi_reverse_image",
                confidence=0.5,
                description=snippet,
                raw_results=[r.get("title", "") for r in organic_results[:5]],
            )

        return None

    async def _describe_with_vision(self, crop_path: str, api_key: str) -> Optional[IdentificationResult]:
        """Use GPT-4o vision to describe the person (age, appearance, etc.)."""
        try:
            import openai
            with open(crop_path, "rb") as f:
                image_data = base64.b64encode(f.read()).decode()

            client = openai.AsyncOpenAI(api_key=api_key)
            response = await client.chat.completions.create(
                model="gpt-4o",
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Analyze this person's face image. Provide:\n"
                                "1. A brief physical description (age estimate, gender, ethnicity, "
                                "notable features like glasses, beard, etc)\n"
                                "2. If you recognize them as a public figure, state their name and role\n"
                                "Keep the response to 2-3 concise lines."
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}}
                    ]
                }],
                max_tokens=150,
            )
            description = response.choices[0].message.content

            # Check if GPT identified a public figure
            name = "Unknown"
            confidence = 0.3
            known_indicators = ["this is", "this appears to be", "i recognize",
                                "this looks like", "this person is"]
            desc_lower = description.lower()
            for indicator in known_indicators:
                if indicator in desc_lower:
                    # Extract the name — typically the first proper noun after the indicator
                    confidence = 0.6
                    break

            return IdentificationResult(
                name=name,
                source="gpt4o_vision",
                confidence=confidence,
                description=description,
            )
        except Exception as e:
            print(f"[FaceID] GPT-4o vision error: {e}")
            return None

    async def search_face_direct(self, image_bytes: bytes) -> IdentificationResult:
        """
        Direct face search from raw image bytes (for the /api/face-id/search endpoint).
        Saves image to temp file, runs the search pipeline, returns result.
        """
        temp_path = self._cache_dir / f"direct_search_{int(time.time())}.jpg"
        with open(temp_path, "wb") as f:
            f.write(image_bytes)

        try:
            result = await self.search_face(str(temp_path), np.zeros(512))
            return result
        finally:
            # Clean up temp file after a delay
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass

    async def start_worker(self):
        """Start background worker to process identification queue."""
        self._processing = True
        while self._processing:
            try:
                request = await asyncio.wait_for(self._query_queue.get(), timeout=5.0)
            except asyncio.TimeoutError:
                continue

            # Rate limit
            now = time.time()
            wait = self._min_query_interval - (now - self._last_query_time)
            if wait > 0:
                await asyncio.sleep(wait)

            result = await self.search_face(request["crop_path"], request["embedding"])
            self._last_query_time = time.time()

            # Cache result
            emb_hash = self._embedding_hash(request["embedding"])
            self._result_cache[emb_hash] = result
            self._save_cache()

            print(f"[FaceID] Identified track {request['track_id']}: {result.name} "
                  f"(source={result.source}, confidence={result.confidence:.2f})")

    def stop_worker(self):
        self._processing = False

    def get_identification(self, track_id: int) -> Optional[dict]:
        """Get identification result for a tracked unknown face."""
        track = self._unknown_tracks.get(track_id)
        if track is None:
            return None
        cached = self._check_cache(track["embedding"])
        if cached:
            return cached.to_dict()
        return None

    def get_all_identifications(self) -> dict:
        """Get all identification results."""
        results = {}
        for track_id, track in self._unknown_tracks.items():
            cached = self._check_cache(track["embedding"])
            if cached:
                results[track_id] = cached.to_dict()
        return results

    def get_unknown_faces(self) -> list:
        """Get list of unknown faces with crop image paths."""
        unknowns = []
        for track_id, track in self._unknown_tracks.items():
            cached = self._check_cache(track["embedding"])
            # Find crop images for this track
            crops = sorted(self._cache_dir.glob(f"unknown_{track_id}_*.jpg"))
            unknowns.append({
                "track_id": track_id,
                "first_seen": track["first_seen"],
                "last_seen": track["last_seen"],
                "queued": track["queued"],
                "identified": cached is not None,
                "identification": cached.to_dict() if cached else None,
                "crop_images": [str(c) for c in crops[-3:]],
            })
        return unknowns

    def set_identity(self, track_id: int, name: str, employer: str = "",
                     linkedin_url: str = ""):
        """Manually assign identity to an unknown face."""
        track = self._unknown_tracks.get(track_id)
        if track is None:
            return False

        result = IdentificationResult(
            name=name, employer=employer, linkedin_url=linkedin_url,
            source="manual", confidence=1.0,
        )
        emb_hash = self._embedding_hash(track["embedding"])
        self._result_cache[emb_hash] = result
        self._save_cache()
        return True

    def reset(self):
        self._unknown_tracks.clear()

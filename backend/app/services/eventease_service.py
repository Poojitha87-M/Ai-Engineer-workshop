
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.config import EVENTEASE_API_URL


def get_vendor_recommendations(
    category: str,
    location: str,
    event: str,
    guests: int,
    budget: float | None = None,
    mode: str = "research",
) -> dict:
    """
    Request vendor recommendations from the EventEase API.

    Returns the API response as a dictionary.
    Raises a clear error if the vendor API is unavailable.
    """

    payload = {
        "category": category,
        "location": location,
        "event": event,
        "guests": guests,
        "budget": budget,
        "mode": mode,
    }

    request = Request(
        url=f"{EVENTEASE_API_URL}/recommendations",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=10) as response:
            result = json.loads(response.read().decode("utf-8"))

        if not isinstance(result, dict):
            raise ValueError("Vendor API returned an unexpected response.")

        return result

    except HTTPError as exc:
        raise RuntimeError(
            f"Vendor API returned HTTP {exc.code}."
        ) from exc

    except URLError as exc:
        raise RuntimeError(
            "Vendor Recommendation API is unavailable. "
            "Check whether it is running on port 8001."
        ) from exc

    except (TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "Could not read a valid response from the Vendor API."
        ) from exc

import httpx

from app.config import settings


class SuperheroAPIError(Exception):
    pass


async def search_superhero(name: str) -> dict:
    """Look up a superhero by name via the Superhero API and return the
    first (best) match. Raises SuperheroAPIError on network failure or if
    no character is found, so callers can fold the failure into the
    response instead of crashing the whole request."""
    url = f"{settings.superhero_api_base_url}/{settings.superhero_api_token}/search/{name}"
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()
    except httpx.HTTPError as exc:
        raise SuperheroAPIError(f"Superhero API request failed: {exc}") from exc

    data = response.json()
    if data.get("response") != "success" or not data.get("results"):
        raise SuperheroAPIError(f"No superhero found matching '{name}'")

    return data["results"][0]


def format_hero_context(hero: dict) -> str:
    biography = hero.get("biography", {})
    powerstats = hero.get("powerstats", {})
    lines = [
        f"Name: {hero.get('name')}",
        f"Full name: {biography.get('full-name')}",
        f"Publisher: {biography.get('publisher')}",
        f"Alignment: {biography.get('alignment')}",
        f"Powerstats: {powerstats}",
    ]
    return "\n".join(lines)

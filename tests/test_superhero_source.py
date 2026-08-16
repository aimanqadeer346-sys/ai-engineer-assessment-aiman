import httpx
import pytest

from app import superhero_source
from app.superhero_source import SuperheroAPIError, format_hero_context, search_superhero


class FakeResponse:
    def __init__(self, json_data):
        self._json_data = json_data

    def raise_for_status(self):
        pass

    def json(self):
        return self._json_data


class FakeAsyncClient:
    def __init__(self, response=None, exc=None):
        self._response = response
        self._exc = exc

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def get(self, url):
        if self._exc:
            raise self._exc
        return self._response


@pytest.mark.asyncio
async def test_search_superhero_success(monkeypatch):
    hero_json = {
        "response": "success",
        "results": [
            {
                "name": "Batman",
                "biography": {
                    "full-name": "Bruce Wayne",
                    "publisher": "DC Comics",
                    "alignment": "good",
                },
                "powerstats": {"intelligence": "100"},
            }
        ],
    }
    fake_client = FakeAsyncClient(response=FakeResponse(hero_json))
    monkeypatch.setattr(superhero_source.httpx, "AsyncClient", lambda **kwargs: fake_client)

    hero = await search_superhero("Batman")
    assert hero["name"] == "Batman"
    context = format_hero_context(hero)
    assert "Bruce Wayne" in context
    assert "DC Comics" in context


@pytest.mark.asyncio
async def test_search_superhero_not_found(monkeypatch):
    not_found_json = {"response": "error", "error": "character not found"}
    fake_client = FakeAsyncClient(response=FakeResponse(not_found_json))
    monkeypatch.setattr(superhero_source.httpx, "AsyncClient", lambda **kwargs: fake_client)

    with pytest.raises(SuperheroAPIError):
        await search_superhero("Nonexistent Hero XYZ")


@pytest.mark.asyncio
async def test_search_superhero_network_error(monkeypatch):
    fake_client = FakeAsyncClient(exc=httpx.ConnectError("boom"))
    monkeypatch.setattr(superhero_source.httpx, "AsyncClient", lambda **kwargs: fake_client)

    with pytest.raises(SuperheroAPIError):
        await search_superhero("Batman")

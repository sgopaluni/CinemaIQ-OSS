# mcp-server

Model Context Protocol server exposing four movie-domain tools:

- `search_movies(query, filters)`
- `get_movie_details(movie_id)`
- `get_reviews(movie_id, source)`
- `compare_films(movie_id_a, movie_id_b)`

Phase 1: skeleton + health endpoints. The MCP tools land in Phase 4.

## Claude Desktop integration

Phase 4 will document the stdio transport setup for Claude Desktop. SSE transport is a stretch goal.

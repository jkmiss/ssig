"""Collectors for the public data sources.

Most modules are split in two: fetch_* talks to the network (and the Fetcher
caches every reply to disk), parse* turns a saved reply into rows and never
touches the network, so I can test the parsers on saved example replies.
censoredplanet.py is the exception: it only loads a CSV export."""

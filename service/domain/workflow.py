"""Route actions for the rental search feature gateway."""

from . import aggregation, context, events, gateway, pagination, registry


def configure(db):
    context.configure(db)
    events.configure(db)
    registry.configure(db)
    pagination.configure(db)


ACTIONS = {
    "publish-consumer": context.publish,
    "read-consumer": context.read,
    "consumer-history": context.history,
    "inspect-context": context.inspect,
    "record-behavior": events.record,
    "retract-behavior": events.retract,
    "erase-session": events.erase,
    "session-status": events.status,
    "arrival-lags": events.arrivals,
    "listing-history": events.listing_history,
    "publish-schema": registry.publish,
    "inspect-schema": registry.inspect,
    "retire-schema": registry.retire,
    "schema-status": registry.status,
    "compare-schemas": registry.compare,
    "check-compatibility": registry.compatibility,
    "summarize-session": aggregation.summarize,
    "online-vector": gateway.online,
    "compare-vectors": gateway.compare,
    "batch-vectors": gateway.batch,
    "verify-vector": gateway.verify,
    "vector-readiness": gateway.readiness,
    "register-catalog": pagination.register_catalog,
    "record-house-view": pagination.record_view,
    "fetch-rental-page": pagination.fetch_page,
}

# Page fetches are naturally idempotent at the transport level: a retried
# request either replays the frozen page or, when the page was never built,
# builds that same page once. Reads never create an extra page.
REPLAY_ACTIONS = ("fetch-rental-page",)

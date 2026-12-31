//! Server-sent event parsing shared by the HTTP providers

use std::future::ready;

use bytes::Bytes;
use eventsource_stream::{Event, EventStreamError, Eventsource};
use futures_util::{Stream, StreamExt};

/// UTF-8 byte order mark
const BOM: &[u8] = b"\xEF\xBB\xBF";

/// Parse a response body as server-sent events
///
/// The parser panics when a stream starts with a byte order mark
/// (RUSTSEC-2026-0733, no fixed release), which would abort the whole gateway,
/// so any leading marks are removed first
pub fn events<S, E>(body: S) -> impl Stream<Item = Result<Event, EventStreamError<E>>>
where
    S: Stream<Item = Result<Bytes, E>>,
{
    // Holds the start of the stream until it is long enough to rule out a mark,
    // which can arrive split across chunks. A shorter stream cannot hold an event
    let mut head = Some(Vec::new());

    body.filter_map(move |chunk| {
        ready(match chunk {
            Ok(bytes) => match head.take() {
                None => Some(Ok(bytes)),
                Some(mut start) => {
                    start.extend_from_slice(&bytes);
                    while start.starts_with(BOM) {
                        start.drain(..BOM.len());
                    }
                    if start.len() < BOM.len() {
                        head = Some(start);
                        None
                    } else {
                        Some(Ok(Bytes::from(start)))
                    }
                }
            },
            Err(error) => Some(Err(error)),
        })
    })
    .eventsource()
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use super::*;

    async fn data(chunks: &[&'static [u8]]) -> Vec<String> {
        let body = futures_util::stream::iter(
            chunks
                .iter()
                .map(|chunk| Ok::<_, Infallible>(Bytes::from_static(chunk))),
        );

        events(body).map(|event| event.unwrap().data).collect().await
    }

    #[tokio::test]
    async fn parses_a_stream_without_a_mark() {
        assert_eq!(data(&[b"data: one\n\ndata: ", b"two\n\n"]).await, ["one", "two"]);
    }

    #[tokio::test]
    async fn removes_a_leading_mark() {
        assert_eq!(data(&[b"\xEF\xBB\xBFdata: one\n\n"]).await, ["one"]);
    }

    #[tokio::test]
    async fn removes_a_mark_split_across_chunks() {
        assert_eq!(
            data(&[b"\xEF", b"", b"\xBB", b"\xBF", b"d", b"ata: one\n\n"]).await,
            ["one"]
        );
    }

    #[tokio::test]
    async fn removes_repeated_marks() {
        assert_eq!(data(&[b"\xEF\xBB\xBF\xEF\xBB", b"\xBFdata: one\n\n"]).await, ["one"]);
    }

    #[tokio::test]
    async fn survives_a_stream_that_is_only_a_mark() {
        assert!(data(&[b"\xEF\xBB\xBF"]).await.is_empty());
    }
}

import { describe, it, expect } from "vitest";
import { parseSSE } from "./api";

const CRLF = (event: string, data: string) => `event: ${event}\r\ndata: ${data}\r\n\r\n`;

describe("parseSSE", () => {
  it("parses CRLF events, which is what the server actually sends", () => {
    // The bug this test exists for: splitting on "\n\n" matches nothing in
    // "\r\n\r\n", so every event was buffered and the screen stayed blank.
    const { events, rest } = parseSSE(CRLF("char", '{"c":"ا"}') + CRLF("char", '{"c":"ل"}'));
    expect(events).toEqual([
      { event: "char", data: '{"c":"ا"}' },
      { event: "char", data: '{"c":"ل"}' },
    ]);
    expect(rest).toBe("");
  });

  it("parses LF events too, so a proxy that rewrites line endings still works", () => {
    const { events } = parseSSE('event: char\ndata: {"c":"م"}\n\n');
    expect(events).toEqual([{ event: "char", data: '{"c":"م"}' }]);
  });

  it("keeps a partial trailing event for the next chunk", () => {
    const { events, rest } = parseSSE(CRLF("char", '{"c":"ا"}') + "event: char\r\ndata: {\"c\"");
    expect(events).toHaveLength(1);
    expect(rest).toBe('event: char\r\ndata: {"c"');
  });

  it("reassembles an event split across two reads", () => {
    const whole = CRLF("done", '{"chars":3}');
    const cut = 14;
    const first = parseSSE(whole.slice(0, cut));
    expect(first.events).toHaveLength(0);
    const second = parseSSE(first.rest + whole.slice(cut));
    expect(second.events).toEqual([{ event: "done", data: '{"chars":3}' }]);
  });

  it("defaults to the message event when none is named", () => {
    const { events } = parseSSE('data: hello\r\n\r\n');
    expect(events).toEqual([{ event: "message", data: "hello" }]);
  });

  it("ignores comment-only keepalive blocks", () => {
    const { events } = parseSSE(": ping\r\n\r\n" + CRLF("char", '{"c":"ه"}'));
    expect(events).toEqual([{ event: "char", data: '{"c":"ه"}' }]);
  });
});

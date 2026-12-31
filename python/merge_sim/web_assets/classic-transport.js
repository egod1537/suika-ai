// Fetch and parse the next engine state while the main thread is drawing.
// There is only one outstanding command per session. Never retry a drop.
export async function request(path, session, data) {
  const headers = {"Content-Type": "application/json"};
  if (session) headers["X-Simulator-Session"] = session;
  const response = await fetch("/api/" + path, {method: "POST", headers, body: JSON.stringify(data)});
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "게임 서버에 연결할 수 없습니다.");
  return result;
}

if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  self.onmessage = async ({data: {session, command}}) => {
    try {
      self.postMessage({result: await request("command", session, command)});
    } catch (error) {
      self.postMessage({error: error.message});
    }
  };
}

export function transport(session, background) {
  const local = command => request("command", session, command);
  if (!background || typeof Worker === "undefined") return local;
  const worker = new Worker(import.meta.url, {type: "module", name: "classic-transport"});
  return command => new Promise((resolve, reject) => {
    worker.onmessage = ({data}) => data.error ? reject(Error(data.error)) : resolve(data.result);
    worker.onerror = event => reject(Error(event.message || "게임 상태를 받아오지 못했습니다."));
    worker.postMessage({session, command});
  });
}

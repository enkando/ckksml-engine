// node web_client.mjs WEB FOLDER SHAPE VECTOR: encrypts VECTOR (JSON) under the key `secret.bin`, written by Python, and
// decrypts the ciphertext `theirs.bin`. Prints JSON. The WebAssembly module is the one of the package.
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const [web, folder, shape, vector] = process.argv.slice(2);
const { default: init, Client } = await import(pathToFileURL(join(web, "ckksml_engine_wasm.js")));
await init({ module_or_path: await readFile(join(web, "ckksml_engine_wasm_bg.wasm")) });
const read = async (name) => new Uint8Array(await readFile(join(folder, name)));

const client = new Client(...JSON.parse(shape), await read("secret.bin"));
await writeFile(join(folder, "ours.bin"), client.encrypt(Float64Array.from(JSON.parse(vector))));
await writeFile(join(folder, "keys.bin"), client.evaluationKeys(Uint32Array.of(1, 2), Uint32Array.of(2, 0)));
const refused = [];
for (const wrong of [() => client.encrypt(Float64Array.of(NaN)), () => client.decrypt(new Uint8Array(9)),
                     () => new Client(4096, 3, 40, 60, 2, 50, 128)]) {
  try {
    wrong();
  } catch (error) {
    refused.push(error.message);
  }
}
const fresh = new Client(...JSON.parse(shape)).secretKey();
console.log(JSON.stringify({ values: Array.from(client.decrypt(await read("theirs.bin")).slice(0, 5)), refused,
                             fresh: Array.from(fresh) }));

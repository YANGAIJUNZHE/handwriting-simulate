package com.handwriting.capture;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;
import org.json.JSONTokener;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** A single writer owns the files. Publish a new snapshot only after a successful commit. */
final class CaptureStore {
    static final int MATH = 0, REFS = 1, OVERRIDE = 2, PHOTOS = 3, TABLES = 4;
    final Map<String, String> symbols = new LinkedHashMap<>(), references = new LinkedHashMap<>(),
            corrections = new LinkedHashMap<>();
    final File photos;
    private final File[] files;
    private final File refs, marker, tableFile;
    private final JSONObject[] records = new JSONObject[3];
    private JSONObject tableDoc;

    CaptureStore(File root, String asset) throws IOException, JSONException {
        File samples = new File(root, "user_samples");
        photos = new File(root, "paper_photos");
        refs = new File(samples, "sdt_refs");
        Files.createDirectories(refs.toPath());
        Files.createDirectories(photos.toPath());
        marker = new File(refs, ".pending.tmp");
        files = new File[]{new File(samples, "math_symbols.json"), new File(refs, "manifest.json"),
                new File(samples, "hanzi_override.json")};
        tableFile = new File(samples, "table_samples.json");
        File external = new File(root, "inventory.json");
        JSONObject inventory = new JSONObject(external.exists() ? read(external) : asset);
        targets(inventory.getJSONArray("math_symbols"), symbols);
        targets(inventory.getJSONArray("punctuation"), symbols);
        targets(inventory.getJSONArray("sdt_reference_hanzi"), references);
        File qa = new File(root, "qa_flagged_hanzi.json");
        if (qa.exists()) addFlags(new JSONTokener(read(qa)).nextValue());
        for (int i = 0; i < files.length; i++)
            records[i] = files[i].exists() ? new JSONObject(read(files[i])) : new JSONObject();
        for (Iterator<String> it = records[OVERRIDE].keys(); it.hasNext(); )
            corrections.putIfAbsent(it.next(), "手动补录");
        tableDoc = tableFile.exists() ? new JSONObject(read(tableFile)) : defaultTableDoc();
        recoverReference();
    }

    private static JSONObject defaultTableDoc() throws JSONException {
        JSONArray rules = new JSONArray();
        for (int y : CaptureCodec.TABLE_RULE_LINES_Y) rules.put(y);
        return new JSONObject()
                .put("canvas_width", CaptureCodec.TABLE_WIDTH)
                .put("canvas_height", CaptureCodec.TABLE_HEIGHT)
                .put("rule_lines_y", rules)
                .put("captures", new JSONArray());
    }

    JSONArray tableCaptures() {
        JSONArray rows = tableDoc == null ? null : tableDoc.optJSONArray("captures");
        return rows == null ? new JSONArray() : rows;
    }

    void saveTable(String name, List<List<CaptureCodec.Point>> strokes,
                   double left, double top, double width, double height) throws IOException, JSONException {
        JSONObject item = CaptureCodec.encodeTableCapture(name, strokes, left, top, width, height);
        JSONObject next = defaultTableDoc();
        JSONArray prev = tableCaptures();
        JSONArray list = new JSONArray();
        for (int i = 0; i < prev.length(); i++) list.put(prev.getJSONObject(i));
        list.put(item);
        next.put("captures", list);
        json(tableFile, next);
        tableDoc = next;
    }

    void deleteTable(String captureId) throws IOException, JSONException {
        JSONObject next = defaultTableDoc();
        JSONArray prev = tableCaptures();
        JSONArray list = new JSONArray();
        for (int i = 0; i < prev.length(); i++) {
            JSONObject row = prev.getJSONObject(i);
            if (!row.getString("id").equals(captureId)) list.put(row);
        }
        next.put("captures", list);
        json(tableFile, next);
        tableDoc = next;
    }

    private static String read(File file) throws IOException {
        String s = new String(Files.readAllBytes(file.toPath()), StandardCharsets.UTF_8);
        return s.startsWith("\uFEFF") ? s.substring(1) : s;
    }

    private static void targets(JSONArray rows, Map<String, String> items) throws JSONException {
        for (int i = 0; i < rows.length(); i++) {
            JSONObject row = rows.getJSONObject(i);
            items.put(row.getString("id"), row.optString("structure", row.getString("label")));
        }
    }

    private void addFlags(Object data) throws JSONException {
        if (data instanceof JSONObject) {
            JSONObject obj = (JSONObject) data;
            if (obj.has("flagged_hanzi")) data = obj.get("flagged_hanzi");
            else if (obj.has("hanzi")) data = obj.get("hanzi");
            else data = obj.length() == 0 ? new JSONArray() : obj.names();
        }
        if (!(data instanceof JSONArray)) throw new JSONException("无效的补录清单");
        JSONArray rows = (JSONArray) data;
        for (int i = 0; i < rows.length(); i++) {
            JSONObject row = rows.optJSONObject(i);
            String ch = row == null ? rows.optString(i) : row.optString("char", row.optString("glyph"));
            if (CaptureCodec.isHanzi(ch)) corrections.put(ch, "待复核");
        }
    }

    interface Writer { void write(OutputStream out) throws IOException; }

    static void atomic(File target, Writer writer) throws IOException {
        File temp = File.createTempFile("capture-", ".tmp", target.getParentFile());
        try {
            try (FileOutputStream out = new FileOutputStream(temp)) {
                writer.write(out);
                out.getFD().sync();
            }
            Files.move(temp.toPath(), target.toPath(), StandardCopyOption.ATOMIC_MOVE,
                    StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(temp.toPath());
        }
    }

    private static void json(File file, JSONObject value) throws IOException {
        String data = value.toString();
        if (data == null) throw new IOException("样本编码失败");
        atomic(file, out -> out.write((data.replace("\\/", "/") + "\n").getBytes(StandardCharsets.UTF_8)));
    }

    JSONArray variants(String id) {
        JSONArray rows = records[MATH].optJSONArray(id);
        return rows == null ? new JSONArray() : rows;
    }

    JSONObject sample(int tab, String id) { return records[tab].optJSONObject(id); }

    int count(int tab, String id) {
        return tab == MATH ? variants(id).length() : records[tab].has(id) ? 1 : 0;
    }

    private void commit(int tab, String key, Object value) throws IOException, JSONException {
        JSONObject next = new JSONObject();
        for (Iterator<String> it = records[tab].keys(); it.hasNext(); ) {
            String k = it.next();
            next.put(k, records[tab].get(k));
        }
        if (value == null) next.remove(key);
        else next.put(key, value);
        json(files[tab], next);
        records[tab] = next;
    }

    private JSONArray copyVariants(String id, String omit) throws JSONException {
        JSONArray rows = records[MATH].has(id) ? records[MATH].getJSONArray(id) : new JSONArray();
        JSONArray next = new JSONArray();
        for (int i = 0; i < rows.length(); i++) {
            JSONObject row = rows.getJSONObject(i);
            if (!row.getString("variant_id").equals(omit)) next.put(row);
        }
        return next;
    }

    void deleteVariant(String id, String variantId) throws IOException, JSONException {
        JSONArray keep = copyVariants(id, variantId);
        commit(MATH, id, keep.length() == 0 ? null : keep);
    }

    void save(int tab, String id, List<List<CaptureCodec.Point>> strokes) throws IOException, JSONException {
        JSONObject record = CaptureCodec.normalize(strokes);
        if (tab == MATH && symbols.containsKey(id)) {
            JSONArray rows = copyVariants(id, null);
            rows.put(record.put("variant_id", CaptureCodec.id()));
            commit(tab, id, rows);
        } else if (tab == OVERRIDE && CaptureCodec.isHanzi(id)) {
            commit(tab, id, record);
        } else if (tab == REFS && references.containsKey(id) && CaptureCodec.isHanzi(id)) {
            recoverReference();
            String name = CaptureCodec.pngName(id);
            record.put("png", name);
            byte[] png = ReferencePng.render(record);
            atomic(marker, out -> out.write(id.getBytes(StandardCharsets.UTF_8)));
            try {
                atomic(new File(refs, name), out -> out.write(png));
                commit(tab, id, record);
            } catch (IOException | JSONException failure) {
                recoverReference();
                throw failure;
            }
            Files.deleteIfExists(marker.toPath());
        } else throw new IllegalArgumentException("无效的采集目标");
    }

    // The manifest is the commit point. A process kill between renames leaves
    // the marker so startup can reconstruct the PNG from the committed strokes.
    private void recoverReference() throws IOException, JSONException {
        if (!marker.exists()) return;
        String ch = read(marker);
        if (!CaptureCodec.isHanzi(ch)) throw new IOException("参考字恢复标记损坏");
        File image = new File(refs, CaptureCodec.pngName(ch));
        if (records[REFS].has(ch)) {
            byte[] png = ReferencePng.render(records[REFS].getJSONObject(ch));
            atomic(image, out -> out.write(png));
        } else Files.deleteIfExists(image.toPath());
        Files.deleteIfExists(marker.toPath());
    }
}

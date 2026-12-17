package com.handwriting.capture;

import org.json.JSONArray;
import org.json.JSONObject;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.time.OffsetDateTime;
import java.util.List;

import java.util.zip.InflaterInputStream;
import static java.nio.charset.StandardCharsets.UTF_8;

import static com.handwriting.capture.CaptureCodec.Point;
import static com.handwriting.capture.CaptureStore.*;
import static org.junit.Assert.*;

public class CaptureCodecTest {
    @Rule public TemporaryFolder temp = new TemporaryFolder();
    final List<Point> line = List.of(new Point(12, 20, .1, 0), new Point(92, 20, .9, 12));
    final List<List<Point>> equal = List.of(line,
            List.of(new Point(12, 60, .5, 21), new Point(92, 60, .5, 36)));

    private String asset() throws IOException {
        return new String(Files.readAllBytes(new File("src/main/assets/inventory.json").toPath()), UTF_8);
    }

    private CaptureStore load() throws Exception {
        return new CaptureStore(temp.getRoot(), asset());
    }

    @Test public void centeredAndTimestamped() throws Exception {
        JSONObject value = CaptureCodec.normalize(equal);
        assertEquals(80, value.getJSONObject("raw_bbox").getInt("width"));
        assertEquals(40, value.getJSONObject("raw_bbox").getInt("height"));
        assertEquals(0, OffsetDateTime.parse(value.getString("created_at")).getOffset().getTotalSeconds());
        List<List<Point>> paths = CaptureCodec.paths(value);
        assertEquals(.25, paths.get(0).get(0).y, 0);
        assertEquals(.75, paths.get(1).get(1).y, 0);
        assertEquals(36, paths.get(1).get(1).ms);
        assertEquals(.9, paths.get(0).get(1).pressure, 0);
        Point tap = CaptureCodec.paths(CaptureCodec.normalize(List.of(List.of(line.get(0))))).get(0).get(0);
        assertEquals(.5, tap.x, 0);
        assertEquals(.5, tap.y, 0);
        assertThrows(IllegalArgumentException.class, () -> CaptureCodec.normalize(List.of()));
        assertThrows(IllegalArgumentException.class, () -> CaptureCodec.normalize(
                List.of(List.of(new Point(2, 2, Double.NaN, 0)))));
        assertTrue(CaptureCodec.photoName().matches("[0-9]{8}T[0-9]{12}Z_[0-9a-f]{12}\\.jpg"));
    }

    @Test public void externalInventoryAndFlags() throws Exception {
        CaptureStore store = load();
        assertEquals(84, store.symbols.size());
        assertEquals(20, store.references.size());
        JSONObject custom = new JSONObject(asset());
        custom.put("math_symbols", new JSONArray());
        Files.write(new File(temp.getRoot(), "inventory.json").toPath(), custom.toString().getBytes(UTF_8));
        Files.write(new File(temp.getRoot(), "qa_flagged_hanzi.json").toPath(),
                "{\"flagged_hanzi\":[\"繁\",{\"char\":\"體\"},{\"glyph\":\"繁\"},\"xy\"]}".getBytes(UTF_8));
        store = load();
        assertEquals(36, store.symbols.size());
        assertEquals(List.of("繁", "體"), List.copyOf(store.corrections.keySet()));
        assertTrue(CaptureCodec.isHanzi("𠀀"));
        assertFalse(CaptureCodec.isHanzi("𠀀大"));
    }

    @Test public void stableDeletionAndAtomicFailure() throws Exception {
        CaptureStore store = load();
        store.save(MATH, "=", equal);
        String id = store.variants("=").getJSONObject(0).getString("variant_id");
        assertTrue(id.matches("[a-f0-9]{32}"));
        store.save(MATH, "=", equal);
        store.deleteVariant("=", id);
        assertEquals(1, load().count(MATH, "="));
        assertNotEquals(id, load().variants("=").getJSONObject(0).getString("variant_id"));
        File file = new File(temp.getRoot(), "user_samples/math_symbols.json");
        byte[] original = Files.readAllBytes(file.toPath());
        assertThrows(IOException.class, () -> atomic(file, out -> {
            out.write(0);
            throw new IOException("full");
        }));
        assertArrayEquals(original, Files.readAllBytes(file.toPath()));
        assertEquals(0, file.getParentFile().listFiles(f -> f.getName().endsWith(".tmp")).length);
    }

    @Test public void referenceRecovery() throws Exception {
        CaptureStore store = load();
        store.save(REFS, "一", List.of(line));
        File dir = new File(temp.getRoot(), "user_samples/sdt_refs");
        File png = new File(dir, "4E00_一.png");
        byte[] previous = Files.readAllBytes(png.toPath());
        Files.write(new File(dir, ".pending.tmp").toPath(), "一".getBytes(UTF_8));
        Files.write(png.toPath(), new byte[]{0});
        load();
        assertArrayEquals(previous, Files.readAllBytes(png.toPath()));
    }

    @Test public void exportForPython() throws Exception {
        CaptureStore store = load();
        store.save(MATH, "=", equal);
        store.save(OVERRIDE, "矩", equal);
        for (String ch : store.references.keySet()) store.save(REFS, ch, List.of(line));
        File folder = new File(temp.getRoot(), "user_samples");
        File png = new File(folder, "sdt_refs/4E00_一.png");
        byte[] encoded = Files.readAllBytes(png.toPath());
        assertEquals(0, encoded[25]); // grayscale
        byte[] rows = new byte[257 * 256];
        try (DataInputStream in = new DataInputStream(new InflaterInputStream(
                new ByteArrayInputStream(encoded, 41, encoded.length - 41)))) {
            in.readFully(rows);
        }
        assertEquals(255, rows[1] & 255);
        assertTrue((rows[128*257+129] & 255) < 32);
        assertTrue((rows[131*257+204] & 255) < (rows[131*257+53] & 255));
        File dest = new File("build/test-exports/user_samples");
        Files.createDirectories(new File(dest, "sdt_refs").toPath());
        try (var paths = Files.walk(folder.toPath())) {
            for (var p : paths.filter(Files::isRegularFile).toList()) {
                Files.copy(p, dest.toPath().resolve(folder.toPath().relativize(p)),
                        java.nio.file.StandardCopyOption.REPLACE_EXISTING);
            }
        }
    }
}

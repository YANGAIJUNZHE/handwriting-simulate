package com.handwriting.capture;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.time.Instant;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.UUID;

/** Capture format shared with tools/capture_app/samples.py. No Android dependencies. */
final class CaptureCodec {
    static final int MAX_POINTS = 50000, MAX_STROKES = 512;
    static final int TABLE_MAX_POINTS = 200000, TABLE_MAX_STROKES = 2048;
    static final int TABLE_WIDTH = 1610, TABLE_HEIGHT = 900;
    static final int[] TABLE_RULE_LINES_Y = {50, 150, 250, 350, 450, 550, 650, 750, 850};
    private static final DateTimeFormatter ISO = utc("yyyy-MM-dd'T'HH:mm:ss.SSSSSSxxx");
    private static final DateTimeFormatter FILE_TIME = utc("yyyyMMdd'T'HHmmssSSSSSS'Z'");

    private static DateTimeFormatter utc(String pattern) {
        return DateTimeFormatter.ofPattern(pattern, Locale.ROOT).withZone(ZoneOffset.UTC);
    }

    static String id() { return UUID.randomUUID().toString().replace("-", ""); }

    static String photoName() {
        return FILE_TIME.format(Instant.now()) + "_" + id().substring(0, 12) + ".jpg";
    }

    static String pngName(String ch) {
        return String.format(Locale.ROOT, "%04X_%s.png", ch.codePointAt(0), ch);
    }

    static boolean isHanzi(String ch) {
        if (ch == null || ch.codePointCount(0, ch.length()) != 1) return false;
        int c = ch.codePointAt(0);
        // Unified ideographs, excluding radicals, compatibility forms and punctuation.
        return (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x4e00 && c <= 0x9fff)
                || (c >= 0x20000 && c <= 0x2a6df) || (c >= 0x2a700 && c <= 0x2b739)
                || (c >= 0x2b740 && c <= 0x2b81d) || (c >= 0x2b820 && c <= 0x2cea1)
                || (c >= 0x2ceb0 && c <= 0x2ebe0) || (c >= 0x2ebf0 && c <= 0x2ee5d)
                || (c >= 0x30000 && c <= 0x3134a) || (c >= 0x31350 && c <= 0x323af);
    }

    static final class Point {
        final double x, y, pressure;
        final long ms;

        Point(double x, double y, double pressure, long ms) {
            this.x = x;
            this.y = y;
            this.pressure = pressure;
            this.ms = ms;
        }
    }

    private static double unit(double offset, double span, double size) {
        double value = offset / size + (1 - span / size) / 2;
        return Math.rint(Math.min(1, Math.max(0, value)) * 1e7) / 1e7;
    }

    static JSONObject normalize(List<List<Point>> strokes) throws JSONException {
        if (strokes.isEmpty() || strokes.size() > MAX_STROKES)
            throw new IllegalArgumentException("需要 1 到 512 条笔画");
        double left = Double.POSITIVE_INFINITY, top = left, right = -left, bottom = -left;
        int count = 0;
        for (List<Point> path : strokes) {
            count += path.size();
            if (path.isEmpty() || count > MAX_POINTS) throw new IllegalArgumentException("笔画为空或采样点过多");
            for (Point p : path) {
                if (!(Math.abs(p.x) <= 1e16 && Math.abs(p.y) <= 1e16 &&
                        p.pressure >= 0 && p.pressure <= 1 && p.ms >= 0 && p.ms <= 1e16))
                    throw new IllegalArgumentException("无效的采样点");
                left = Math.min(left, p.x);
                right = Math.max(right, p.x);
                top = Math.min(top, p.y);
                bottom = Math.max(bottom, p.y);
            }
        }
        double width = right - left, height = bottom - top;
        double size = Math.max(width, height);
        if (size == 0) size = 1;
        JSONArray paths = new JSONArray();
        for (List<Point> path : strokes) {
            JSONArray points = new JSONArray();
            for (Point p : path) {
                points.put(new JSONArray().put(unit(p.x - left, width, size))
                        .put(unit(p.y - top, height, size)).put(p.pressure).put(p.ms));
            }
            paths.put(points);
        }
        JSONObject box = new JSONObject().put("x_min", left).put("y_min", top)
                .put("x_max", right).put("y_max", bottom).put("width", width).put("height", height);
        return new JSONObject().put("strokes", paths).put("raw_bbox", box)
                .put("created_at", ISO.format(Instant.now()));
    }

    static JSONObject encodeTableCapture(String name, List<List<Point>> strokes,
                                         double left, double top, double width, double height) throws JSONException {
        if (strokes.isEmpty() || strokes.size() > TABLE_MAX_STROKES)
            throw new IllegalArgumentException("表格需要 1 到 2048 条笔画");
        if (!(width > 1 && height > 1))
            throw new IllegalArgumentException("无效的表格画布尺寸");
        int count = 0;
        JSONArray paths = new JSONArray();
        for (List<Point> path : strokes) {
            count += path.size();
            if (path.isEmpty() || count > TABLE_MAX_POINTS)
                throw new IllegalArgumentException("表格笔画为空或采样点过多");
            JSONArray points = new JSONArray();
            for (Point p : path) {
                if (!(Math.abs(p.x) <= 1e16 && Math.abs(p.y) <= 1e16 &&
                        p.pressure >= 0 && p.pressure <= 1 && p.ms >= 0 && p.ms <= 1e16))
                    throw new IllegalArgumentException("无效的采样点");
                double lx = Math.rint(Math.max(0, Math.min(TABLE_WIDTH, (p.x - left) * TABLE_WIDTH / width)) * 100.0) / 100.0;
                double ly = Math.rint(Math.max(0, Math.min(TABLE_HEIGHT, (p.y - top) * TABLE_HEIGHT / height)) * 100.0) / 100.0;
                double pr = Math.rint(p.pressure * 10000.0) / 10000.0;
                points.put(new JSONArray().put(lx).put(ly).put(pr).put(p.ms));
            }
            paths.put(points);
        }
        String label = name == null || name.trim().isEmpty() ? "Hilbert计算结果" : name.trim();
        return new JSONObject()
                .put("id", id())
                .put("name", label)
                .put("timestamp", ISO.format(Instant.now()))
                .put("strokes", paths);
    }

    static List<List<Point>> paths(JSONObject record) throws JSONException {
        JSONArray paths = record.getJSONArray("strokes");
        List<List<Point>> result = new ArrayList<>();
        for (int i = 0; i < paths.length(); i++) {
            JSONArray line = paths.getJSONArray(i);
            List<Point> points = new ArrayList<>();
            for (int j = 0; j < line.length(); j++) {
                JSONArray p = line.getJSONArray(j);
                points.add(new Point(p.getDouble(0), p.getDouble(1), p.getDouble(2), p.getLong(3)));
            }
            result.add(points);
        }
        return result;
    }
}

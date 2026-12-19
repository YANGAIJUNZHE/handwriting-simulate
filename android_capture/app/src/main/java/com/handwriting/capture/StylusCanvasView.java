package com.handwriting.capture;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.DashPathEffect;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.Rect;
import android.os.Build;
import android.view.MotionEvent;
import android.view.View;
import android.widget.Toast;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import static com.handwriting.capture.CaptureCodec.Point;

final class StylusCanvasView extends View {
    static final class Draft {
        final List<List<Point>> paths = new ArrayList<>();
        int width, height, count;
        long start;
    }

    private final Paint ink = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint guide = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Path curve = new Path();
    private final DashPathEffect dashed;
    private final float dp;
    private Bitmap bitmap;
    private Canvas cache;
    private Draft draft;
    private String glyph;
    private boolean math, ghost, penOnly, tableMode;
    private int pointer = -1;
    private float sheetLeft, sheetTop, sheetWidth, sheetHeight;

    StylusCanvasView(Context context) {
        super(context);
        dp = getResources().getDisplayMetrics().density;
        dashed = new DashPathEffect(new float[]{5*dp, 4*dp}, 0);
        ink.setColor(0xff18334a);
        ink.setStyle(Paint.Style.STROKE);
        ink.setStrokeCap(Paint.Cap.ROUND);
        ink.setStrokeJoin(Paint.Join.ROUND);
        setFocusable(true);
    }

    void bind(Draft draft, String glyph, boolean math, boolean ghost, boolean penOnly) {
        finishStroke();
        this.draft = draft;
        this.glyph = glyph;
        this.math = math;
        this.ghost = ghost;
        this.penOnly = penOnly;
        this.tableMode = false;
        rebuild();
    }

    void bindTable(Draft draft, boolean penOnly) {
        finishStroke();
        this.draft = draft;
        this.glyph = "TABLE";
        this.math = false;
        this.ghost = false;
        this.penOnly = penOnly;
        this.tableMode = true;
        rebuild();
    }

    float sheetLeft() { return sheetLeft; }
    float sheetTop() { return sheetTop; }
    float sheetWidth() { return sheetWidth; }
    float sheetHeight() { return sheetHeight; }

    private void updateSheetRect(int w, int h) {
        float padX = 10 * dp, padY = 8 * dp;
        float availW = Math.max(1f, w - 2 * padX);
        float availH = Math.max(1f, h - 2 * padY);
        float aspect = (float) CaptureCodec.TABLE_WIDTH / CaptureCodec.TABLE_HEIGHT;
        if (availW / availH > aspect) {
            sheetHeight = availH;
            sheetWidth = availH * aspect;
        } else {
            sheetWidth = availW;
            sheetHeight = availW / aspect;
        }
        sheetLeft = (w - sheetWidth) / 2f;
        sheetTop = (h - sheetHeight) / 2f;
    }

    void setPenOnly(boolean value) { penOnly = value; }
    void setGhost(boolean value) { ghost = value; invalidate(); }

    void undo() {
        pointer = -1;
        if (!draft.paths.isEmpty()) draft.count -= draft.paths.remove(draft.paths.size()-1).size();
        rebuild();
    }

    void clear() {
        pointer = -1;
        draft.paths.clear();
        draft.count = 0;
        rebuild();
    }

    @Override protected void onSizeChanged(int w, int h, int oldW, int oldH) {
        if (w <= 0 || h <= 0) return;
        if (Build.VERSION.SDK_INT >= 29)
            setSystemGestureExclusionRects(Collections.singletonList(new Rect(0, 0, w, h)));
        bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        cache = new Canvas(bitmap);
        rebuild();
    }

    // Resize all strokes with a single scale, including drafts kept across rotation.
    private void rebuild() {
        if (cache == null || draft == null) return;
        bitmap.eraseColor(0);
        int w = bitmap.getWidth(), h = bitmap.getHeight();
        updateSheetRect(w, h);
        if (draft.width > 0 && (draft.width != w || draft.height != h)) {
            double scale = Math.min((double) w / draft.width, (double) h / draft.height);
            double dx = (w - draft.width * scale) / 2, dy = (h - draft.height * scale) / 2;
            for (List<Point> path : draft.paths) {
                for (int i = 0; i < path.size(); i++) {
                    Point p = path.get(i);
                    path.set(i, new Point(p.x * scale + dx, p.y * scale + dy, p.pressure, p.ms));
                }
            }
        }
        draft.width = w;
        draft.height = h;
        for (List<Point> path : draft.paths) {
            for (int i = 0; i < path.size(); i++) drawSegment(path, i);
            tail(path);
        }
        invalidate();
    }

    private void width(double pressure) {
        if (tableMode) ink.setStrokeWidth(dp * (0.95f + 2.4f * (float) pressure));
        else ink.setStrokeWidth(dp * (1.4f + 4.5f * (float) pressure));
    }

    // Incremental midpoint quadratics keep the live drawing cost per event constant.
    private void drawSegment(List<Point> path, int i) {
        Point p = path.get(i);
        if (i == 0) {
            width(p.pressure);
            cache.drawPoint((float) p.x, (float) p.y, ink);
            return;
        }
        Point b = path.get(i - 1), a = path.get(Math.max(0, i - 2));
        width((p.pressure + b.pressure) / 2);
        curve.rewind();
        curve.moveTo((float) (a.x + b.x) / 2, (float) (a.y + b.y) / 2);
        curve.quadTo((float) b.x, (float) b.y, (float) (p.x + b.x) / 2, (float) (p.y + b.y) / 2);
        cache.drawPath(curve, ink);
    }

    private void tail(List<Point> path) {
        int n = path.size();
        if (n < 2) return;
        Point a = path.get(n-2), b = path.get(n-1);
        width(b.pressure);
        cache.drawLine((float) (a.x + b.x) / 2, (float) (a.y + b.y) / 2,
                (float) b.x, (float) b.y, ink);
    }

    private void finishStroke() {
        if (pointer != -1) {
            tail(draft.paths.get(draft.paths.size()-1));
            pointer = -1;
        }
    }

    private void append(float x, float y, float pressure, long time) {
        List<Point> line = draft.paths.get(draft.paths.size()-1);
        int maxPoints = tableMode ? CaptureCodec.TABLE_MAX_POINTS : CaptureCodec.MAX_POINTS;
        if (draft.count >= maxPoints) return;
        line.add(new Point(x, y, Math.max(0, Math.min(1, pressure)), Math.max(0, time - draft.start)));
        draft.count++;
        drawSegment(line, line.size()-1);
        if (draft.count == maxPoints) limit();
    }

    private void limit() {
        Toast.makeText(getContext(), "已达采样上限，请保存或撤销", Toast.LENGTH_SHORT).show();
    }

    @Override public boolean onTouchEvent(MotionEvent e) {
        if (!isEnabled() || glyph.isEmpty() || cache == null) return false;
        int action = e.getActionMasked(), index = e.getActionIndex();
        if (action == MotionEvent.ACTION_CANCEL) {
            if (pointer != -1) undo();
            return true;
        }
        if (action == MotionEvent.ACTION_DOWN || action == MotionEvent.ACTION_POINTER_DOWN) {
            int type = e.getToolType(index);
            // Consume even a palm DOWN so we still receive the stylus POINTER_DOWN.
            if (pointer != -1 || !(type == MotionEvent.TOOL_TYPE_STYLUS ||
                    (!penOnly && type == MotionEvent.TOOL_TYPE_FINGER))) return true;
            int maxStrokes = tableMode ? CaptureCodec.TABLE_MAX_STROKES : CaptureCodec.MAX_STROKES;
            int maxPoints = tableMode ? CaptureCodec.TABLE_MAX_POINTS : CaptureCodec.MAX_POINTS;
            if (draft.paths.size() >= maxStrokes || draft.count >= maxPoints) {
                limit();
                return true;
            }
            getParent().requestDisallowInterceptTouchEvent(true);
            pointer = e.getPointerId(index);
            if (draft.paths.isEmpty()) draft.start = e.getEventTime();
            draft.paths.add(new ArrayList<>());
        }
        if (pointer == -1) return true;
        boolean up = action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_POINTER_UP;
        if (up && e.getPointerId(index) != pointer) return true;
        if (up && Build.VERSION.SDK_INT >= 33 && (e.getFlags() & MotionEvent.FLAG_CANCELED) != 0) {
            undo();
            return true;
        }
        int i = e.findPointerIndex(pointer);
        if (i < 0) return true;
        for (int n = 0; n < e.getHistorySize(); n++)
            append(e.getHistoricalX(i, n), e.getHistoricalY(i, n),
                    e.getHistoricalPressure(i, n), e.getHistoricalEventTime(n));
        append(e.getX(i), e.getY(i), e.getPressure(i), e.getEventTime());
        if (up) finishStroke();
        postInvalidateOnAnimation();
        return true;
    }

    @Override protected void onDraw(Canvas c) {
        float w = getWidth(), h = getHeight();
        if (tableMode) {
            updateSheetRect((int) w, (int) h);
            guide.setPathEffect(null);
            guide.setStyle(Paint.Style.STROKE);
            guide.setStrokeWidth(dp);
            guide.setColor(0xffe0d5d0);
            c.drawRect(sheetLeft, sheetTop, sheetLeft + sheetWidth, sheetTop + sheetHeight, guide);
            guide.setColor(0x66c43c35);
            guide.setStrokeWidth(1.1f * dp);
            for (int ry : CaptureCodec.TABLE_RULE_LINES_Y) {
                float y = sheetTop + sheetHeight * ry / CaptureCodec.TABLE_HEIGHT;
                c.drawLine(sheetLeft + 4 * dp, y, sheetLeft + sheetWidth - 4 * dp, y, guide);
            }
            if (bitmap != null) c.drawBitmap(bitmap, 0, 0, null);
            return;
        }
        float side = Math.min(w, h) * .86f;
        float left = (w - side) / 2, top = (h - side) / 2;
        guide.setStyle(Paint.Style.STROKE);
        guide.setStrokeWidth(dp);
        guide.setColor(0xffd0dedb);
        if (!math) c.drawRect(left, top, left + side, top + side, guide);
        else c.drawLine(.055f*w, .70f*h, .945f*w, .70f*h, guide);
        guide.setPathEffect(dashed);
        guide.setColor(0xffdce6e5);
        c.drawLine(w/2, top, w/2, top + side, guide);
        c.drawLine(left, h/2, left + side, h/2, guide);
        if (math) {
            for (float ratio : new float[]{.22f, .36f, .84f})
                c.drawLine(.055f*w, ratio*h, .945f*w, ratio*h, guide);
        } else {
            c.drawLine(left, top, left + side, top + side, guide);
            c.drawLine(left, top + side, left + side, top, guide);
        }
        guide.setPathEffect(null);
        guide.setStyle(Paint.Style.FILL);
        guide.setTextAlign(Paint.Align.CENTER);
        if (ghost && !glyph.isEmpty()) {
            guide.setTextSize(math ? Math.min(.67f*h, .76f*w) : .78f*side);
            guide.setColor(0x17266560);
            c.drawText(glyph, w/2, math ? h*.70f : (h-guide.ascent()-guide.descent())/2, guide);
        }
        if (bitmap != null) c.drawBitmap(bitmap, 0, 0, null);
    }
}

package com.handwriting.capture;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.Intent;
import android.content.res.Configuration;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.LruCache;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.*;

import androidx.core.content.FileProvider;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import static android.view.ViewGroup.LayoutParams.MATCH_PARENT;
import static android.view.ViewGroup.LayoutParams.WRAP_CONTENT;
import static com.handwriting.capture.CaptureStore.*;

public final class MainActivity extends Activity {
    private static final int CAMERA = 10, PICK = 11;
    private static final int WHITE = 0xffffffff, DARK = 0xff173640, TEAL = 0xff006c61,
            TINT = 0xffd8eee8, MUTED = 0xff526c72, LINE = 0xffd6e2e1;
    private static final String[] TABS = {"数学符号与标点", "SDT 参考字", "汉字补录", "空白纸拍照", "表格"};
    private static final String TABLE_REFERENCE =
            "参考内容（Hilbert计算结果）\n"
            + "阶数(n)  |  条件数 κ2(Hn)  |  相对残差(加扰动)  |  相对误差(加扰动)  |  理论上界  |  相对误差(无扰动)\n"
            + "5   |  4.77×10^5   |  7.13×10^-9  |  2.41×10^-3  |  3.40×10^-3  |  3.53×10^-12\n"
            + "8   |  1.53×10^10  |  6.82×10^-9  |  6.41×10^1   |  1.04×10^2   |  5.62×10^-8\n"
            + "10  |  1.60×10^13  |  6.71×10^-9  |  6.19×10^4   |  1.08×10^5   |  6.49×10^-5\n"
            + "12  |  1.64×10^16  |  5.90×10^-9  |  6.08×10^7   |  9.68×10^7   |  2.00×10^-1";
    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private final LruCache<File, Bitmap> previews = new LruCache<>(12);
    private final Map<String, StylusCanvasView.Draft> drafts = new HashMap<>();
    private final String[] selected = {"", "", ""};
    private CaptureStore store;
    private int tab;
    private boolean penOnly, ghost, incomplete, wide, busy, showTableRef = true;
    private LinearLayout root;
    private StylusCanvasView canvas;
    private List<String> visible;
    private Map<String, String> items;

    @Override protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        penOnly = getPreferences(0).getBoolean("pen", true);
        ghost = getPreferences(0).getBoolean("ghost", true);
        if (saved != null) tab = saved.getInt("tab");
        try {
            File external = getExternalFilesDir(null);
            if (external == null) throw new IOException("应用存储不可用");
            try (InputStream in = getAssets().open("inventory.json")) {
                ByteArrayOutputStream buffer = new ByteArrayOutputStream();
                byte[] block = new byte[8192];
                int n;
                while ((n = in.read(block)) != -1) buffer.write(block, 0, n);
                store = new CaptureStore(new File(external, "handwriting_capture"),
                        new String(buffer.toByteArray(), StandardCharsets.UTF_8));
            }
            render();
        } catch (Exception e) {
            setContentView(label("无法读取采集目录，已保留原文件。\n" + e.getMessage(), 18, DARK));
        }
    }

    @Override protected void onSaveInstanceState(Bundle state) {
        state.putInt("tab", tab);
        super.onSaveInstanceState(state);
    }

    @Override public void onConfigurationChanged(Configuration config) {
        super.onConfigurationChanged(config);
        if (store != null && !busy) render();
    }

    @Override protected void onDestroy() {
        io.shutdown();
        super.onDestroy();
    }

    private int dp(int n) { return Math.round(n * getResources().getDisplayMetrics().density); }

    private LinearLayout box(boolean vertical) {
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(vertical ? LinearLayout.VERTICAL : LinearLayout.HORIZONTAL);
        layout.setGravity(Gravity.CENTER_VERTICAL);
        return layout;
    }

    private void surface(View v, int color, int rim) {
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(color);
        bg.setCornerRadius(dp(12));
        if (rim != 0) bg.setStroke(dp(1), rim);
        v.setBackground(bg);
    }

    private void add(LinearLayout parent, View child, int w, int h, float weight) {
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(w > 0 ? dp(w) : w, h > 0 ? dp(h) : h, weight);
        p.setMargins(dp(3), dp(3), dp(3), dp(3));
        parent.addView(child, p);
    }

    private TextView label(String s, int size, int color) {
        TextView v = new TextView(this);
        v.setText(s);
        v.setTextSize(size);
        v.setTextColor(color);
        v.setGravity(Gravity.CENTER);
        v.setPadding(dp(6), 0, dp(6), 0);
        return v;
    }

    private Button button(String name, boolean primary, Runnable action) {
        Button b = new Button(this);
        b.setAllCaps(false);
        b.setText(name);
        b.setTextSize(15);
        b.setMinWidth(0);
        b.setMinimumWidth(0);
        b.setPadding(dp(10), 0, dp(10), 0);
        b.setTextColor(primary ? WHITE : DARK);
        b.setStateListAnimator(null);
        surface(b, primary ? TEAL : WHITE, primary ? 0 : LINE);
        b.setOnClickListener(v -> { if (!busy) action.run(); });
        return b;
    }

    private HorizontalScrollView strip(View content) {
        HorizontalScrollView scroller = new HorizontalScrollView(this);
        scroller.addView(content);
        scroller.setHorizontalScrollBarEnabled(false);
        return scroller;
    }

    private void toast(String text) { Toast.makeText(this, text, Toast.LENGTH_SHORT).show(); }

    private void render() {
        wide = getResources().getConfiguration().screenWidthDp >= 680 &&
                getResources().getConfiguration().orientation == Configuration.ORIENTATION_LANDSCAPE;
        root = box(true);
        root.setGravity(Gravity.TOP);
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            v.setPadding(dp(8) + insets.getSystemWindowInsetLeft(), dp(6) + insets.getSystemWindowInsetTop(),
                    dp(8) + insets.getSystemWindowInsetRight(), dp(6) + insets.getSystemWindowInsetBottom());
            return insets.consumeSystemWindowInsets();
        });
        LinearLayout tabs = box(false);
        for (int i = 0; i < TABS.length; i++) {
            int to = i;
            String name = TABS[i] + (i == REFS ? " (" + store.references.size() + "字)" : "");
            add(tabs, button(name, tab == i, () -> { tab = to; render(); }), WRAP_CONTENT, 44, 0);
        }
        HorizontalScrollView bar = strip(tabs);
        add(root, bar, MATCH_PARENT, 50, 0);
        bar.post(() -> bar.scrollTo(Math.max(0, tabs.getChildAt(tab).getRight() - bar.getWidth()), 0));
        if (tab == PHOTOS) photos();
        else if (tab == TABLES) tables();
        else writing();
        setContentView(root);
        root.requestApplyInsets();
    }

    private int needed() { return tab == MATH ? 3 : 1; }

    private void writing() {
        items = tab == MATH ? store.symbols : tab == REFS ? store.references : store.corrections;
        visible = new ArrayList<>();
        int done = 0, total = 0;
        for (String key : items.keySet()) {
            int n = store.count(tab, key);
            total += n;
            if (n >= needed()) done++;
            if (tab != MATH || !incomplete || n < needed()) visible.add(key);
        }
        if (!visible.contains(selected[tab])) {
            selected[tab] = visible.isEmpty() ? "" : visible.get(0);
            for (String key : visible) {
                if (store.count(tab, key) < needed()) { selected[tab] = key; break; }
            }
        }
        String id = selected[tab];
        canvas = new StylusCanvasView(this);
        surface(canvas, WHITE, LINE);
        canvas.bind(drafts.computeIfAbsent(tab + id, k -> new StylusCanvasView.Draft()), id, tab == MATH, ghost, penOnly);

        LinearLayout options = box(false);
        add(options, label("完成 " + done + "/" + items.size() + (tab == MATH ? "   ·   " + total + " 份" : ""), 15, TEAL),
                WRAP_CONTENT, 42, 0);
        if (tab == MATH) add(options, button("仅未完成", incomplete, () -> {
            incomplete = !incomplete;
            render();
        }), WRAP_CONTENT, 42, 0);
        if (tab == OVERRIDE) add(options, button("＋ 添加汉字", true, this::addHanzi), WRAP_CONTENT, 42, 0);
        add(options, toggle("pen", "仅手写笔", "笔+触控", penOnly), WRAP_CONTENT, 42, 0);
        add(options, toggle("ghost", "字帖已开", "字帖已关", ghost), WRAP_CONTENT, 42, 0);
        add(root, strip(options), MATCH_PARENT, 48, 0);
        if (id.isEmpty()) {
            add(root, label(tab == OVERRIDE ? "暂无待复核的字，点击「添加汉字」开始补录" : "已全部完成，关闭「仅未完成」可继续采集",
                    18, MUTED), MATCH_PARENT, 0, 1);
            return;
        }

        LinearLayout body = box(!wide);
        add(root, body, MATCH_PARENT, 0, 1);
        picker(body, id);
        LinearLayout center = box(true);
        add(body, center, wide ? 0 : MATCH_PARENT, wide ? MATCH_PARENT : 0, 1);
        LinearLayout title = box(false);
        add(title, label(id, 32, DARK), 60, 44, 0);
        add(title, label(items.get(id), 15, MUTED), WRAP_CONTENT, 44, 0);
        add(title, label(store.count(tab, id) + "/" + needed() + (tab == MATH ? " 份" : ""), 16, TEAL), 0, 44, 1);
        add(center, title, MATCH_PARENT, 46, 0);
        add(center, canvas, MATCH_PARENT, 0, 1);
        LinearLayout actions = box(true);
        actions.setGravity(Gravity.TOP);
        if (wide) {
            ScrollView scroller = new ScrollView(this);
            scroller.addView(actions);
            add(body, scroller, 200, MATCH_PARENT, 0);
        } else add(body, actions, MATCH_PARENT, WRAP_CONTENT, 0);
        LinearLayout row = box(false);
        add(row, button("撤销", false, canvas::undo), 0, 48, 1);
        add(row, button("清空", false, canvas::clear), 0, 48, 1);
        add(actions, row, MATCH_PARENT, WRAP_CONTENT, 0);
        LinearLayout saveRow = box(wide);
        String save = tab != MATH && store.count(tab, id) > 0 ? "更新样本" : "保存";
        add(saveRow, button(save, true, () -> save(false)), wide ? MATCH_PARENT : 0, 52, wide ? 0 : 1);
        add(saveRow, button("保存并下一个", false, () -> save(true)), wide ? MATCH_PARENT : 0, 52, wide ? 0 : 1);
        add(actions, saveRow, MATCH_PARENT, WRAP_CONTENT, 0);
        LinearLayout nav = box(false);
        add(nav, button("上一个", false, () -> move(-1)), 0, 48, 1);
        add(nav, button("下一个", false, () -> move(1)), 0, 48, 1);
        add(actions, nav, MATCH_PARENT, WRAP_CONTENT, 0);
        thumbnails(actions, id);
    }

    private Button toggle(String key, String on, String off, boolean initial) {
        Button b = button(initial ? on : off, initial, () -> {});
        b.setSelected(initial);
        b.setOnClickListener(v -> {
            if (busy) return;
            boolean enabled = !v.isSelected();
            b.setSelected(enabled);
            b.setText(enabled ? on : off);
            b.setTextColor(enabled ? WHITE : DARK);
            surface(b, enabled ? TEAL : WHITE, enabled ? 0 : LINE);
            if (key.equals("pen")) canvas.setPenOnly(penOnly = enabled);
            else canvas.setGhost(ghost = enabled);
            getPreferences(0).edit().putBoolean(key, enabled).apply();
        });
        return b;
    }

    private void picker(LinearLayout body, String id) {
        GridLayout grid = new GridLayout(this);
        grid.setColumnCount(wide ? 3 : visible.size());
        View current = null;
        for (String key : visible) {
            int n = store.count(tab, key);
            Button tile = button(key + "\n" + n + "/" + needed(), key.equals(id), () -> {
                selected[tab] = key;
                render();
            });
            tile.setTextSize(17);
            tile.setPadding(0, 0, 0, 0);
            tile.setContentDescription(items.get(key) + " " + n + "/" + needed());
            if (id.equals(key)) current = tile;
            else if (n >= needed()) surface(tile, TINT, 0);
            GridLayout.LayoutParams params = new GridLayout.LayoutParams();
            params.width = dp(54);
            params.height = dp(62);
            params.setMargins(dp(2), dp(2), dp(2), dp(2));
            grid.addView(tile, params);
        }
        View focus = current;
        if (wide) {
            ScrollView scroll = new ScrollView(this);
            scroll.addView(grid);
            add(body, scroll, 180, MATCH_PARENT, 0);
            scroll.post(() -> scroll.scrollTo(0, focus.getTop() - scroll.getHeight()/3));
        } else {
            HorizontalScrollView scroll = strip(grid);
            add(body, scroll, MATCH_PARENT, 68, 0);
            scroll.post(() -> scroll.scrollTo(focus.getLeft() - scroll.getWidth()/3, 0));
        }
    }

    private void move(int step) {
        selected[tab] = visible.get(Math.floorMod(visible.indexOf(selected[tab]) + step, visible.size()));
        render();
    }

    private void addHanzi() {
        EditText input = new EditText(this);
        input.setSingleLine();
        input.setHint("输入一个汉字");
        AlertDialog dialog = new AlertDialog.Builder(this).setTitle("手动补录").setView(input)
                .setNegativeButton("取消", null).setPositiveButton("开始书写", null).show();
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v -> {
            String ch = input.getText().toString().trim();
            if (!CaptureCodec.isHanzi(ch)) { input.setError("请输入一个汉字"); return; }
            store.corrections.putIfAbsent(ch, "手动补录");
            selected[OVERRIDE] = ch;
            dialog.dismiss();
            render();
        });
    }

    private interface Job { void run() throws Exception; }

    private void runJob(Job job, Runnable success) {
        if (busy) return;
        busy = true;
        if (canvas != null) canvas.setEnabled(false);
        root.setAlpha(.7f);
        io.execute(() -> {
            try {
                job.run();
                runOnUiThread(() -> {
                    if (isDestroyed()) return;
                    busy = false;
                    success.run();
                });
            } catch (Exception e) {
                runOnUiThread(() -> {
                    if (isDestroyed()) return;
                    busy = false;
                    toast("操作失败，原稿已保留。" + e.getMessage());
                    render();
                });
            }
        });
    }

    private void save(boolean next) {
        String id = selected[tab];
        String key = tab + id;
        StylusCanvasView.Draft draft = drafts.get(key);
        if (draft.paths.isEmpty()) { toast("请先书写"); return; }
        int mode = tab;
        runJob(() -> store.save(mode, id, draft.paths), () -> {
            drafts.remove(key);
            toast("已保存 " + id);
            if (next || (tab == MATH && incomplete && store.count(tab, id) >= 3)) move(1);
            else render();
        });
    }

    private Bitmap preview(JSONObject sample) throws JSONException {
        Bitmap bitmap = Bitmap.createBitmap(152, 152, Bitmap.Config.ARGB_8888);
        Canvas c = new Canvas(bitmap);
        Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
        p.setColor(DARK);
        p.setStrokeCap(Paint.Cap.ROUND);
        for (List<CaptureCodec.Point> stroke : CaptureCodec.paths(sample)) {
            float x = 0, y = 0;
            for (CaptureCodec.Point point : stroke) {
                float u = 16 + 120*(float) point.x, v = 16 + 120*(float) point.y;
                p.setStrokeWidth(2 + 4*(float) point.pressure);
                if (x > 0) c.drawLine(x, y, u, v, p);
                else c.drawPoint(u, v, p);
                x = u;
                y = v;
            }
        }
        return bitmap;
    }

    private void thumbnails(LinearLayout actions, String id) {
        int n = store.count(tab, id);
        if (n == 0) return;
        LinearLayout row = box(false);
        String hint = tab == MATH ? "已保存 · 点按删除" : "已保存";
        add(wide ? actions : row, label(hint, 13, MUTED), wide ? MATCH_PARENT : WRAP_CONTENT, 32, 0);
        for (int i = 0; i < n; i++) {
            try {
                JSONObject record = tab == MATH ? store.variants(id).getJSONObject(i) : store.sample(tab, id);
                ImageView tile = new ImageView(this);
                surface(tile, WHITE, LINE);
                tile.setImageBitmap(preview(record));
                tile.setContentDescription(id + " 样本 " + (i + 1));
                if (tab == MATH) {
                    String variant = record.getString("variant_id");
                    tile.setOnClickListener(v -> confirm("删除这个「" + id + "」样本？",
                            () -> store.deleteVariant(id, variant)));
                }
                add(row, tile, wide ? 56 : 64, wide ? 56 : 64, 0);
            } catch (JSONException e) {
                add(row, label("样本格式异常", 13, MUTED), WRAP_CONTENT, 40, 0);
            }
        }
        add(actions, strip(row), MATCH_PARENT, WRAP_CONTENT, 0);
    }

    private void confirm(String title, Job deletion) {
        if (!busy) new AlertDialog.Builder(this).setTitle(title).setNegativeButton("取消", null)
                .setPositiveButton("删除", (d, w) -> runJob(deletion, this::render)).show();
    }

    private File cameraFile() { return new File(getCacheDir(), "camera/paper.jpg"); }

    private void takePhoto() {
        try {
            File file = cameraFile();
            Files.createDirectories(file.getParentFile().toPath());
            Files.deleteIfExists(file.toPath());
            Uri uri = FileProvider.getUriForFile(this, getPackageName() + ".camera", file);
            Intent launch = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
            launch.putExtra(MediaStore.EXTRA_OUTPUT, uri);
            launch.setClipData(ClipData.newRawUri("paper", uri));
            launch.addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION | Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivityForResult(launch, CAMERA);
        } catch (IOException | RuntimeException error) { toast("相机不可用，请从相册选择"); }
    }

    private void pickPhoto() {
        try {
            startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT)
                    .addCategory(Intent.CATEGORY_OPENABLE).setType("image/*"), PICK);
        } catch (RuntimeException error) { toast("无法打开相册"); }
    }

    @Override protected void onActivityResult(int code, int result, Intent data) {
        super.onActivityResult(code, result, data);
        if (result != RESULT_OK || store == null) return;
        Uri uri = code == CAMERA ? Uri.fromFile(cameraFile()) : data == null ? null : data.getData();
        if (uri == null) { toast("未找到照片"); return; }
        runJob(() -> {
            PaperPhotos.save(getContentResolver(), uri, store.photos);
            if (code == CAMERA) cameraFile().delete();
        }, () -> { toast("照片已保存"); render(); });
    }

    private void photos() {
        LinearLayout row = box(false);
        add(row, button("拍摄空白纸", true, this::takePhoto), 0, 50, 1);
        add(row, button("从相册选择", false, this::pickPhoto), 0, 50, 1);
        add(root, row, MATCH_PARENT, WRAP_CONTENT, 0);
        File[] files = store.photos.listFiles(f -> f.isFile() && f.getName().endsWith(".jpg"));
        if (files == null) { toast("无法读取照片目录"); return; }
        Arrays.sort(files, Collections.reverseOrder());
        add(root, label("共 " + files.length + " 张   ·   拍全纸张四角，保留桌面边缘   ·   点按照片删除", 15, MUTED),
                MATCH_PARENT, 44, 0);
        GridView grid = new GridView(this);
        grid.setNumColumns(GridView.AUTO_FIT);
        grid.setColumnWidth(dp(180));
        grid.setVerticalSpacing(dp(10));
        grid.setHorizontalSpacing(dp(10));
        grid.setAdapter(new BaseAdapter() {
            public int getCount() { return files.length; }
            public Object getItem(int position) { return files[position]; }
            public long getItemId(int position) { return position; }
            public View getView(int position, View recycled, ViewGroup parent) {
                ImageView image = recycled == null ? new ImageView(MainActivity.this) : (ImageView) recycled;
                image.setLayoutParams(new AbsListView.LayoutParams(MATCH_PARENT, dp(220)));
                surface(image, WHITE, LINE);
                File file = files[position];
                Bitmap cached = previews.get(file);
                image.setImageBitmap(cached);
                image.setTag(file);
                image.setContentDescription(file.getName());
                if (cached != null) return image;
                io.execute(() -> {
                    Bitmap bmp = PaperPhotos.thumbnail(file);
                    if (bmp != null) previews.put(file, bmp);
                    runOnUiThread(() -> { if (image.getTag() == file) image.setImageBitmap(bmp); });
                });
                return image;
            }
        });
        grid.setOnItemClickListener((parent, v, i, id) ->
                confirm("删除这张空白纸照片？", () -> Files.delete(files[i].toPath())));
        add(root, grid, MATCH_PARENT, 0, 1);
    }

    private void tables() {
        StylusCanvasView.Draft tableDraft = drafts.computeIfAbsent("table_draft", k -> new StylusCanvasView.Draft());
        canvas = new StylusCanvasView(this);
        surface(canvas, WHITE, LINE);
        canvas.bindTable(tableDraft, penOnly);

        org.json.JSONArray saved = store.tableCaptures();
        LinearLayout topBar = box(false);
        add(topBar, label("手写表格 · 已保存 " + saved.length() + " 份", 15, TEAL), WRAP_CONTENT, 42, 0);
        add(topBar, toggle("pen", "仅手写笔", "笔+触控", penOnly), WRAP_CONTENT, 42, 0);
        add(topBar, button(showTableRef ? "隐藏参考" : "显示参考", showTableRef, () -> {
            showTableRef = !showTableRef;
            render();
        }), WRAP_CONTENT, 42, 0);
        add(topBar, button("撤销", false, canvas::undo), WRAP_CONTENT, 42, 0);
        add(topBar, button("清空", false, () -> {
            if (tableDraft.paths.isEmpty()) return;
            new AlertDialog.Builder(this).setTitle("清空当前手写表格？")
                    .setNegativeButton("取消", null)
                    .setPositiveButton("清空", (d, w) -> canvas.clear()).show();
        }), WRAP_CONTENT, 42, 0);
        add(topBar, button("保存表格", true, this::saveTable), WRAP_CONTENT, 42, 0);
        add(root, strip(topBar), MATCH_PARENT, 48, 0);

        if (showTableRef) {
            TextView ref = new TextView(this);
            ref.setText(TABLE_REFERENCE);
            ref.setTextSize(12);
            ref.setTextColor(DARK);
            ref.setPadding(dp(10), dp(6), dp(10), dp(6));
            surface(ref, TINT, LINE);
            add(root, ref, MATCH_PARENT, WRAP_CONTENT, 0);
        }

        add(root, canvas, MATCH_PARENT, 0, 1);

        if (saved.length() > 0) {
            LinearLayout row = box(false);
            add(row, label("已保存表格 · 点按删除", 13, MUTED), WRAP_CONTENT, 40, 0);
            for (int i = saved.length() - 1; i >= 0; i--) {
                try {
                    JSONObject item = saved.getJSONObject(i);
                    String capId = item.getString("id");
                    String name = item.optString("name", "表格");
                    int strokeCount = item.getJSONArray("strokes").length();
                    LinearLayout card = box(true);
                    surface(card, WHITE, LINE);
                    ImageView thumb = new ImageView(this);
                    thumb.setImageBitmap(tablePreview(item));
                    add(card, thumb, 140, 78, 0);
                    add(card, label(name + " (" + strokeCount + "笔)", 11, DARK), 140, 22, 0);
                    card.setOnClickListener(v -> confirm("删除表格样本「" + name + "」？",
                            () -> store.deleteTable(capId)));
                    add(row, card, WRAP_CONTENT, WRAP_CONTENT, 0);
                } catch (JSONException e) {
                    add(row, label("表格格式异常", 12, MUTED), WRAP_CONTENT, 40, 0);
                }
            }
            add(root, strip(row), MATCH_PARENT, WRAP_CONTENT, 0);
        }
    }

    private void saveTable() {
        StylusCanvasView.Draft tableDraft = drafts.get("table_draft");
        if (tableDraft == null || tableDraft.paths.isEmpty()) {
            toast("请先手写表格");
            return;
        }
        EditText input = new EditText(this);
        input.setSingleLine();
        input.setText("Hilbert计算结果");
        input.selectAll();
        new AlertDialog.Builder(this).setTitle("保存手写表格").setView(input)
                .setNegativeButton("取消", null)
                .setPositiveButton("保存", (d, w) -> {
                    String name = input.getText().toString().trim();
                    float sl = canvas.sheetLeft(), st = canvas.sheetTop(),
                            sw = canvas.sheetWidth(), sh = canvas.sheetHeight();
                    runJob(() -> store.saveTable(name, tableDraft.paths, sl, st, sw, sh), () -> {
                        drafts.remove("table_draft");
                        toast("表格已保存");
                        render();
                    });
                }).show();
    }

    private Bitmap tablePreview(JSONObject item) throws JSONException {
        int bw = 280, bh = 156;
        Bitmap bitmap = Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888);
        Canvas c = new Canvas(bitmap);
        Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
        p.setColor(0x44c43c35);
        p.setStrokeWidth(1f);
        for (int ry : CaptureCodec.TABLE_RULE_LINES_Y) {
            float y = bh * (float) ry / CaptureCodec.TABLE_HEIGHT;
            c.drawLine(4, y, bw - 4, y, p);
        }
        p.setColor(DARK);
        p.setStrokeCap(Paint.Cap.ROUND);
        for (List<CaptureCodec.Point> stroke : CaptureCodec.paths(item)) {
            float x = -1, y = -1;
            for (CaptureCodec.Point pt : stroke) {
                float u = bw * (float) pt.x / CaptureCodec.TABLE_WIDTH;
                float v = bh * (float) pt.y / CaptureCodec.TABLE_HEIGHT;
                p.setStrokeWidth(1.0f + 1.5f * (float) pt.pressure);
                if (x >= 0) c.drawLine(x, y, u, v, p);
                else c.drawPoint(u, v, p);
                x = u;
                y = v;
            }
        }
        return bitmap;
    }
}

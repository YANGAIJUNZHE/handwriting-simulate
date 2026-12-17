package com.handwriting.capture;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Arrays;
import java.util.List;
import java.util.zip.CRC32;
import java.util.zip.DeflaterOutputStream;

import static com.handwriting.capture.CaptureCodec.Point;

/** Match the web renderer's 4x tapered strokes, then encode PNG colour type 0.
 * Bitmap.compress would store an RGB(A) image, even for monochrome pixels. */
final class ReferencePng {
    private static final int SCALE = 4, SIZE = 256, WIDTH = SIZE * SCALE;
    private final byte[] pixels = new byte[WIDTH * WIDTH];

    static byte[] render(JSONObject sample) throws JSONException, IOException {
        ReferencePng image = new ReferencePng();
        Arrays.fill(image.pixels, (byte) 255);
        for (List<Point> path : CaptureCodec.paths(sample)) {
            double px = 0, py = 0, pr = 0;
            for (Point point : path) {
                double x = (42 + point.x * 172) * SCALE, y = (42 + point.y * 172) * SCALE;
                double r = (1.3 + point.pressure * 3.2) * SCALE;
                if (pr != 0) image.segment(px, py, pr, x, y, r);
                image.disc(x, y, r);
                px = x;
                py = y;
                pr = r;
            }
        }
        return image.encode();
    }

    private void disc(double x, double y, double r) {
        for (int row = (int) Math.ceil(y - r); row <= y + r; row++) {
            double width = Math.sqrt(Math.max(0, r * r - (row - y) * (row - y)));
            Arrays.fill(pixels, row * WIDTH + (int) Math.ceil(x - width),
                    row * WIDTH + (int) (x + width) + 1, (byte) 12);
        }
    }

    private void segment(double x, double y, double r, double u, double v, double s) {
        double dx = u - x, dy = v - y, length = Math.hypot(dx, dy);
        if (length == 0) return;
        double pad = Math.max(r, s);
        for (int j = (int) (Math.min(y, v) - pad); j <= Math.max(y, v) + pad; j++) {
            for (int i = (int) (Math.min(x, u) - pad); i <= Math.max(x, u) + pad; i++) {
                double t = ((i - x) * dx + (j - y) * dy) / (length * length);
                if (t >= 0 && t <= 1 && Math.abs((i - x) * dy - (j - y) * dx)
                        <= length * (r + (s - r) * t)) pixels[j * WIDTH + i] = 12;
            }
        }
    }

    // Separable Lanczos-3. The outer margin is white, including beyond the image.
    private static byte[] reduce(byte[] src, int lines) {
        double[] kernel = new double[6 * SCALE];
        double sum = 0;
        for (int i = 0; i < kernel.length; i++) {
            double a = Math.PI * ((i + .5) / SCALE - 3);
            sum += kernel[i] = 3 * Math.sin(a) * Math.sin(a / 3) / (a * a);
        }
        byte[] result = new byte[lines * SIZE];
        for (int row = 0; row < lines; row++) {
            for (int col = 0; col < SIZE; col++) {
                double value = 0;
                for (int i = 0; i < kernel.length; i++) {
                    int x = col * SCALE - 10 + i;
                    value += kernel[i] * (x < 0 || x >= WIDTH ? 255 : src[row * WIDTH + x] & 255);
                }
                result[col * lines + row] = (byte) Math.min(255, Math.max(0, Math.round(value / sum)));
            }
        }
        return result;
    }

    private byte[] encode() throws IOException {
        byte[] gray = reduce(reduce(pixels, WIDTH), SIZE);
        ByteArrayOutputStream data = new ByteArrayOutputStream();
        try (DeflaterOutputStream deflate = new DeflaterOutputStream(data)) {
            for (int i = 0; i < SIZE; i++) {
                deflate.write(0); // filter: None
                deflate.write(gray, i * SIZE, SIZE);
            }
        }
        ByteArrayOutputStream png = new ByteArrayOutputStream();
        DataOutputStream out = new DataOutputStream(png);
        out.writeLong(0x89504E470D0A1A0AL);
        chunk(out, "IHDR", new byte[]{0,0,1,0, 0,0,1,0, 8,0,0,0,0});
        chunk(out, "IDAT", data.toByteArray());
        chunk(out, "IEND", new byte[0]);
        return png.toByteArray();
    }

    private static void chunk(DataOutputStream out, String name, byte[] data) throws IOException {
        CRC32 crc = new CRC32();
        out.writeInt(data.length);
        out.writeBytes(name);
        for (int i = 0; i < 4; i++) crc.update(name.charAt(i));
        out.write(data);
        crc.update(data);
        out.writeInt((int) crc.getValue());
    }
}

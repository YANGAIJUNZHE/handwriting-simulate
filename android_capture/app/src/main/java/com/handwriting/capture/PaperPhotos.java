package com.handwriting.capture;

import android.content.ContentResolver;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.media.ExifInterface;
import android.net.Uri;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;

/** Copy full camera JPEGs (including EXIF). Convert other picker formats to JPEG. */
final class PaperPhotos {
    static void save(ContentResolver resolver, Uri source, File folder) throws IOException {
        File target = new File(folder, CaptureCodec.photoName());
        BitmapFactory.Options options = new BitmapFactory.Options();
        options.inJustDecodeBounds = true;
        try (InputStream in = resolver.openInputStream(source)) {
            BitmapFactory.decodeStream(in, null, options);
        }
        if (options.outWidth < 1 || options.outHeight < 1 ||
                (long) options.outWidth * options.outHeight > 50_000_000)
            throw new IOException("请选择有效的照片（最多 5000 万像素）");
        boolean jpeg = "image/jpeg".equals(options.outMimeType);
        options.inJustDecodeBounds = false;
        options.inSampleSize = sampleSize(options, jpeg ? 512 : 4096);
        Bitmap bitmap;
        try (InputStream in = resolver.openInputStream(source)) {
            bitmap = BitmapFactory.decodeStream(in, null, options);
        }
        if (bitmap == null) throw new IOException("照片无法解码");
        try {
            CaptureStore.atomic(target, out -> {
                if (jpeg) {
                    try (InputStream in = resolver.openInputStream(source)) {
                        if (in == null) throw new IOException("无法读取照片");
                        byte[] buffer = new byte[65536];
                        int n;
                        while ((n = in.read(buffer)) > 0) out.write(buffer, 0, n);
                    }
                } else if (!bitmap.compress(Bitmap.CompressFormat.JPEG, 96, out)) {
                    throw new IOException("照片编码失败");
                }
            });
        } finally {
            bitmap.recycle();
        }
    }

    private static int sampleSize(BitmapFactory.Options options, int limit) {
        int n = 1;
        while (Math.max(options.outWidth, options.outHeight) / n > limit) n *= 2;
        return n;
    }

    static Bitmap thumbnail(File path) {
        BitmapFactory.Options options = new BitmapFactory.Options();
        options.inJustDecodeBounds = true;
        BitmapFactory.decodeFile(path.getPath(), options);
        options.inJustDecodeBounds = false;
        options.inSampleSize = sampleSize(options, 480);
        Bitmap image = BitmapFactory.decodeFile(path.getPath(), options);
        if (image == null) return null;
        try {
            ExifInterface exif = new ExifInterface(path.getPath());
            int orientation = exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, 1);
            Matrix matrix = new Matrix();
            if (orientation == 6) matrix.postRotate(90);
            if (orientation == 3) matrix.postRotate(180);
            if (orientation == 8) matrix.postRotate(270);
            return Bitmap.createBitmap(image, 0, 0, image.getWidth(), image.getHeight(), matrix, true);
        } catch (IOException ignored) {
            return image;
        }
    }
}

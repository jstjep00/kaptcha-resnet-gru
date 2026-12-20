import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Properties;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;
import javax.imageio.ImageIO;

import io.nuvo.kaptcha.impl.DefaultKaptcha;
import io.nuvo.kaptcha.util.Config;

/**
 * Generates kaptcha training images that match the real-world captchas this
 * project targets: 200x50, water ripple, no border, JPEG at ImageIO's default
 * quality (0.75, same as the kaptcha servlet), and the captcha text as the file name.
 *
 * Usage: java DatasetGenerator OUT_DIR COUNT [AVOID_DIR ...]
 *
 * Texts already used in OUT_DIR or any AVOID_DIR are never generated again, so
 * every file name stays a unique label. Any -Dkaptcha.* system property is passed
 * to kaptcha, e.g. -Dkaptcha.obscurificator.impl=io.nuvo.kaptcha.impl.ShadowGimpy.
 */
public class DatasetGenerator {
    /** Give up if this many draws in a row are all texts that already exist. */
    private static final int MAX_REPEATS = 1_000_000;

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("usage: DatasetGenerator OUT_DIR COUNT [AVOID_DIR ...]");
            System.exit(2);
        }
        File out = new File(args[0]);
        out.mkdirs();
        int count = Integer.parseInt(args[1]);

        Set<String> taken = ConcurrentHashMap.newKeySet();
        addLabels(out, taken);
        for (int i = 2; i < args.length; i++) {
            addLabels(new File(args[i]), taken);
        }
        Properties props = kaptchaProperties();
        int threads = Runtime.getRuntime().availableProcessors();
        System.out.printf("%d labels already taken; generating %d into %s on %d threads%n",
                taken.size(), count, out, threads);

        AtomicInteger claimed = new AtomicInteger();
        AtomicInteger written = new AtomicInteger();
        long start = System.nanoTime();
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        List<Future<Void>> jobs = new ArrayList<>();
        for (int t = 0; t < threads; t++) {
            jobs.add(pool.submit(() -> {
                DefaultKaptcha kaptcha = new DefaultKaptcha();
                kaptcha.setConfig(new Config(props));
                int repeats = 0;
                while (claimed.get() < count) {
                    String text = kaptcha.createText();
                    if (!taken.add(text)) {
                        if (++repeats >= MAX_REPEATS) {
                            throw new IllegalStateException("no unused texts left to generate");
                        }
                        continue;
                    }
                    repeats = 0;
                    if (claimed.incrementAndGet() > count) {
                        break;
                    }
                    ImageIO.write(kaptcha.createImage(text), "jpg", new File(out, text + ".jpg"));
                    int n = written.incrementAndGet();
                    if (n % 5000 == 0) {
                        double secs = (System.nanoTime() - start) / 1e9;
                        System.out.printf("%d/%d  %.0f img/s%n", n, count, n / secs);
                    }
                }
                return null;
            }));
        }
        try {
            for (Future<Void> job : jobs) {
                job.get();
            }
        } finally {
            pool.shutdownNow();
        }
        double secs = (System.nanoTime() - start) / 1e9;
        System.out.printf("done: %d images in %.1fs (%.0f img/s)%n",
                written.get(), secs, written.get() / secs);
    }

    /** Everything stock except the border, which the real captchas don't have. */
    private static Properties kaptchaProperties() {
        Properties props = new Properties();
        props.setProperty("kaptcha.border", "no");
        for (String name : System.getProperties().stringPropertyNames()) {
            if (name.startsWith("kaptcha.")) {
                props.setProperty(name, System.getProperty(name));
            }
        }
        return props;
    }

    /** Adds the text of every image in dir; "abcde_3.png" counts as "abcde". */
    private static void addLabels(File dir, Set<String> taken) {
        File[] files = dir.listFiles();
        if (files == null) {
            return;
        }
        for (File f : files) {
            String name = f.getName();
            int dot = name.lastIndexOf('.');
            if (dot < 0) {
                continue;
            }
            String ext = name.substring(dot + 1).toLowerCase();
            if (!ext.equals("jpg") && !ext.equals("jpeg") && !ext.equals("png")) {
                continue;
            }
            taken.add(name.substring(0, dot).replaceFirst("_\\d+$", ""));
        }
    }
}

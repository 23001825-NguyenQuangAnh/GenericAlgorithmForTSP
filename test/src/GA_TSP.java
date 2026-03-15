import java.io.*;
import java.util.*;
import java.io.File;

class Individual {
    int[] tour;
    double fitness;

    public Individual(int n) {
        tour = new int[n];
    }

    public Individual copy() {
        Individual clone = new Individual(tour.length);
        clone.tour = tour.clone();
        clone.fitness = fitness;
        return clone;
    }
}

public class GA_TSP {

    static int POP_SIZE = 1000;
    static int GENERATIONS = 1000;
    static double PC = 0.9;
    static double PM = 0.25;
    static int TOURNAMENT_SIZE = 5;

    static Random rand = new Random();
    static int[][] dist;
    static int N;

    static class Point {
        double x, y;

        Point(double x, double y) {
            this.x = x;
            this.y = y;
        }
    }

    static int euc2d(Point a, Point b) {
        double dx = a.x - b.x;
        double dy = a.y - b.y;
        return (int) Math.floor(Math.sqrt(dx * dx + dy * dy) + 0.5);
    }

    static int[][] readTspEuc2D(String filename) {
        int dimension = 0;
        String edgeType = null;

        List<Point> points = new ArrayList<>();

        try (Scanner sc = new Scanner(new File(filename))) {
            boolean readCoords = false;

            while (sc.hasNextLine()) {
                String line = sc.nextLine().trim();
                if (line.isEmpty()) continue;

                if (line.startsWith("DIMENSION")) {
                    String[] parts = line.split(":");
                    dimension = Integer.parseInt(parts[1].trim());
                    continue;
                }

                if (line.startsWith("EDGE_WEIGHT_TYPE")) {
                    String[] parts = line.split(":");
                    edgeType = parts[1].trim();
                    continue;
                }

                if (line.equals("NODE_COORD_SECTION")) {
                    readCoords = true;
                    continue;
                }

                if (line.equals("EOF")) break;

                if (readCoords) {
                    if (line.equals("DISPLAY_DATA_SECTION")) break;
                    if (line.equals("EDGE_WEIGHT_SECTION")) break;

                    String[] parts = line.split("\\s+");
                    if (parts.length < 3) continue;

                    double x = Double.parseDouble(parts[1]);
                    double y = Double.parseDouble(parts[2]);
                    points.add(new Point(x, y));
                }
            }
        } catch (Exception e) {
            throw new RuntimeException(e);
        }

        if (dimension <= 0) throw new IllegalArgumentException("DIMENSION not found");
        if (dimension >= 1000) return null;
        if (edgeType == null || !edgeType.equalsIgnoreCase("EUC_2D")) return null;
        if (points.size() != dimension) return null;

        int[][] matrix = new int[dimension][dimension];
        for (int i = 0; i < dimension; i++) {
            for (int j = i + 1; j < dimension; j++) {
                int d = euc2d(points.get(i), points.get(j));
                matrix[i][j] = d;
                matrix[j][i] = d;
            }
        }
        return matrix;
    }

    static double evaluate(Individual ind) {
        long total = 0;

        for (int i = 0; i < N - 1; i++)
            total += dist[ind.tour[i]][ind.tour[i + 1]];

        total += dist[ind.tour[N - 1]][ind.tour[0]];

        ind.fitness = 1.0 / (double) total;
        return ind.fitness;
    }

    static Individual randomIndividual() {
        Individual ind = new Individual(N);

        for (int i = 0; i < N; i++) ind.tour[i] = i;

        for (int i = N - 1; i > 0; i--) {
            int j = rand.nextInt(i + 1);
            int tmp = ind.tour[i];
            ind.tour[i] = ind.tour[j];
            ind.tour[j] = tmp;
        }

        return ind;
    }

    static Individual tournament(List<Individual> pop) {
        Individual best = null;

        for (int i = 0; i < TOURNAMENT_SIZE; i++) {
            Individual ind = pop.get(rand.nextInt(pop.size()));
            if (best == null || ind.fitness > best.fitness) best = ind;
        }

        return best.copy();
    }

    static Individual[] orderCrossoverOX(Individual p1, Individual p2) {
        Individual c1 = new Individual(N);
        Individual c2 = new Individual(N);

        Arrays.fill(c1.tour, -1);
        Arrays.fill(c2.tour, -1);

        int a = rand.nextInt(N);
        int b = rand.nextInt(N);
        if (a > b) { int t = a; a = b; b = t; }

        for (int i = a; i <= b; i++) {
            c1.tour[i] = p1.tour[i];
            c2.tour[i] = p2.tour[i];
        }

        fillOX(c1.tour, p2.tour, a, b);
        fillOX(c2.tour, p1.tour, a, b);

        return new Individual[]{c1, c2};
    }

    static void fillOX(int[] child, int[] donor, int a, int b) {
        int idx = (b + 1) % N;

        for (int k = 0; k < N; k++) {
            int gene = donor[(b + 1 + k) % N];
            if (!contains(child, gene)) {
                child[idx] = gene;
                idx = (idx + 1) % N;
            }
        }
    }

    static boolean contains(int[] arr, int v) {
        for (int x : arr) if (x == v) return true;
        return false;
    }

    static void mutateInversion(Individual ind) {
        int i = rand.nextInt(N);
        int j = rand.nextInt(N);
        if (i > j) { int t = i; i = j; j = t; }

        while (i < j) {
            int tmp = ind.tour[i];
            ind.tour[i] = ind.tour[j];
            ind.tour[j] = tmp;
            i++;
            j--;
        }
    }

    static void twoOpt(Individual ind) {
        boolean improved = true;
        int limit = 50;

        while (improved && limit-- > 0) {
            improved = false;
            for (int i = 0; i < N - 1; i++) {
                int a = ind.tour[i];
                int b = ind.tour[(i + 1) % N];

                for (int j = i + 2; j < N - (i == 0 ? 1 : 0); j++) {
                    int c = ind.tour[j];
                    int d = ind.tour[(j + 1) % N];

                    int before = dist[a][b] + dist[c][d];
                    int after = dist[a][c] + dist[b][d];

                    if (after < before) {
                        reverseSegment(ind.tour, i + 1, j);
                        improved = true;
                    }
                }
            }
        }
    }

    static void reverseSegment(int[] arr, int l, int r) {
        while (l < r) {
            int t = arr[l];
            arr[l] = arr[r];
            arr[r] = t;
            l++;
            r--;
        }
    }

    static Individual best(List<Individual> pop) {
        Individual best = pop.get(0);
        for (Individual i : pop) if (i.fitness > best.fitness) best = i;
        return best;
    }

    static String baseNameNoExt(String fileName) {
        int dot = fileName.lastIndexOf('.');
        return dot >= 0 ? fileName.substring(0, dot) : fileName;
    }

    public static void main(String[] args) throws Exception {
        File folder = new File("data");
        File[] files = folder.listFiles((dir, name) -> name.endsWith(".tsp"));

        if (files == null || files.length == 0) {
            System.out.println("No .tsp files found in the data directory.");
            return;
        }

        Arrays.sort(files, Comparator.comparing(File::getName));

        try (PrintWriter out = new PrintWriter(new FileWriter("ga_results.csv"))) {
            out.println("name,ga_distance");

            for (File file : files) {
                dist = readTspEuc2D(file.getPath());
                if (dist == null) continue;

                N = dist.length;

                List<Individual> population = new ArrayList<>();
                for (int i = 0; i < POP_SIZE; i++) {
                    Individual ind = randomIndividual();
                    if (i < 20) twoOpt(ind);
                    evaluate(ind);
                    population.add(ind);
                }

                for (int g = 0; g < GENERATIONS; g++) {
                    List<Individual> newPop = new ArrayList<>();

                    Individual elite = best(population).copy();
                    twoOpt(elite);
                    evaluate(elite);
                    newPop.add(elite);

                    while (newPop.size() < POP_SIZE) {
                        Individual p1 = tournament(population);
                        Individual p2 = tournament(population);

                        Individual c1, c2;

                        if (rand.nextDouble() < PC) {
                            Individual[] children = orderCrossoverOX(p1, p2);
                            c1 = children[0];
                            c2 = children[1];
                        } else {
                            c1 = p1.copy();
                            c2 = p2.copy();
                        }

                        if (rand.nextDouble() < PM) mutateInversion(c1);
                        if (rand.nextDouble() < PM) mutateInversion(c2);

                        if (rand.nextDouble() < 0.2) twoOpt(c1);
                        if (rand.nextDouble() < 0.2) twoOpt(c2);

                        evaluate(c1);
                        evaluate(c2);

                        newPop.add(c1);
                        if (newPop.size() < POP_SIZE) newPop.add(c2);
                    }

                    population = newPop;
                }

                Individual best = best(population);
                long bestDist = Math.round(1.0 / best.fitness);

                String name = baseNameNoExt(file.getName());
                out.println(name + "," + bestDist);
                System.out.println(name + " -> " + bestDist);
            }
        }
    }
}
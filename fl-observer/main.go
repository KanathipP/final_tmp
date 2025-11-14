package main

import (
	"bufio"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"
	"github.com/go-chi/cors"
	_ "github.com/lib/pq"

	_ "flobserver/docs" // ให้ตรงกับ module ใน go.mod

	httpSwagger "github.com/swaggo/http-swagger"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/clientcmd"
	"k8s.io/client-go/util/homedir"

	metricsclientset "k8s.io/metrics/pkg/client/clientset/versioned"
)

// ===== Swagger metadata =====

// @title           Federated Training Observer API
// @version         0.1
// @description     POC service: pull training events from Kubernetes pod logs into Postgres and expose them via HTTP.
// @BasePath        /api/v1

var db *sql.DB

const (
	kubeNamespace     = "flwr"
	kubeLabelSelector = "name=superexec"
)

var (
	kubeClient    *kubernetes.Clientset
	metricsClient *metricsclientset.Clientset
)

// ===== Event envelope + payload structs =====

// Envelope is one log event from Python (JSON 1 line)
type Envelope struct {
	Event   string          `json:"event"`
	Payload json.RawMessage `json:"payload"`
}

type ReadlinePayload struct {
	Text string `json:"text"`
}

type SetStatePayload struct {
	FLTrainingID string `json:"fl_training_id"`
	PartitionID  int    `json:"partition_id"`
	State        string `json:"state"`
}

type CreateTrainingGraphPayload struct {
	FLTrainingID string  `json:"fl_training_id"`
	PartitionID  int     `json:"partition_id"`
	ServerRound  int     `json:"server_round"`
	Optimizer    string  `json:"optimizer"`
	LearningRate float64 `json:"learning_rate"`
	NumEpochs    int     `json:"num_epochs"`
	BatchSize    int     `json:"batch_size"`
}

type AddOneEpochTrainingGraphPointPayload struct {
	FLTrainingID         string  `json:"fl_training_id"`
	PartitionID          int     `json:"partition_id"`
	ServerRound          int     `json:"server_round"`
	TrainedBatch         int     `json:"trained_batch"`
	CurrentEpoch         int     `json:"current_epoch"`
	TrainLoss            float64 `json:"train_loss"`
	ValLoss              float64 `json:"val_loss"`
	Accuracy             float64 `json:"accuracy"`
	EpochTrainingElapsed float64 `json:"epoch_training_elapsed_time"`
}

type CreateTestingGraphPayload struct {
	FLTrainingID string `json:"fl_training_id"`
	PartitionID  int    `json:"partition_id"`
}

type AddOneServerRoundTestingGraphPointPayload struct {
	FLTrainingID string  `json:"fl_training_id"`
	PartitionID  int     `json:"partition_id"`
	ServerRound  int     `json:"server_round"`
	Criterion    string  `json:"criterion"`
	BatchSize    int     `json:"batch_size"`
	TestLoss     float64 `json:"test_loss"`
	Accuracy     float64 `json:"accuracy"`
}

// ===== Response models for API =====

type TrainingListItem struct {
	FLTrainingID string    `json:"fl_training_id"`
	CreatedAt    time.Time `json:"created_at"`
}

type ClientListItem struct {
	ID          int       `json:"id"`
	PartitionID int       `json:"partition_id"`
	Role        *string   `json:"role,omitempty"`
	CreatedAt   time.Time `json:"created_at"`
	LastSeenAt  time.Time `json:"last_seen_at"`
}

type TrainingGraphPoint struct {
	Epoch            int      `json:"epoch"`
	TrainedBatch     int      `json:"trained_batch"`
	TrainLoss        *float64 `json:"train_loss,omitempty"`
	ValLoss          *float64 `json:"val_loss,omitempty"`
	Accuracy         *float64 `json:"accuracy,omitempty"`
	EpochElapsedTime *float64 `json:"epoch_elapsed_time,omitempty"`
}

type TestingGraphPoint struct {
	ServerRound int      `json:"server_round"`
	Criterion   *string  `json:"criterion,omitempty"`
	BatchSize   *int     `json:"batch_size,omitempty"`
	TestLoss    *float64 `json:"test_loss,omitempty"`
	Accuracy    *float64 `json:"accuracy,omitempty"`
}

type TrainingGraphSummary struct {
	GraphID      int       `json:"graph_id"`
	ServerRound  int       `json:"server_round"`
	Optimizer    *string   `json:"optimizer,omitempty"`
	LearningRate *float64  `json:"learning_rate,omitempty"`
	NumEpochs    *int      `json:"num_epochs,omitempty"`
	BatchSize    *int      `json:"batch_size,omitempty"`
	CreatedAt    time.Time `json:"created_at"`
}

// node usage dto (แบบเดียวกับตัวอย่างของคุณ)
type NodeUsage struct {
	Node          string `json:"node"`
	CPU_m         int64  `json:"cpu_m"`        // used (จาก metrics-server)
	MemoryBytes   int64  `json:"memory_bytes"` // used (จาก metrics-server)
	AllocCPU_m    int64  `json:"alloc_cpu_m"`
	AllocMemBytes int64  `json:"alloc_mem_bytes"`
}

// ===== Helpers =====

func mustGetEnv(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func initDB() {
	dsn := mustGetEnv("DB_DSN", "postgres://fluser:flpass@localhost:5432/flobserver?sslmode=disable")

	var err error
	db, err = sql.Open("postgres", dsn)
	if err != nil {
		log.Fatalf("open DB: %v", err)
	}
	if err := db.Ping(); err != nil {
		log.Fatalf("ping DB: %v", err)
	}
	log.Println("Connected to DB")
}

// ensure fl_trainings + training_clients row exist, return client_id
func ensureTrainingAndClient(flTrainingID string, partitionID int) (clientID int, err error) {
	tx, err := db.Begin()
	if err != nil {
		return 0, err
	}
	defer tx.Rollback()

	_, err = tx.Exec(`
		INSERT INTO fl_trainings (fl_training_id)
		VALUES ($1)
		ON CONFLICT (fl_training_id) DO NOTHING
	`, flTrainingID)
	if err != nil {
		return 0, err
	}

	err = tx.QueryRow(`
		SELECT id FROM training_clients
		WHERE fl_training_id = $1 AND partition_id = $2
	`, flTrainingID, partitionID).Scan(&clientID)
	if err == sql.ErrNoRows {
		err = tx.QueryRow(`
			INSERT INTO training_clients (fl_training_id, partition_id)
			VALUES ($1, $2)
			RETURNING id
		`, flTrainingID, partitionID).Scan(&clientID)
	}
	if err != nil {
		return 0, err
	}

	_, err = tx.Exec(`
		UPDATE training_clients
		SET last_seen_at = now()
		WHERE id = $1
	`, clientID)
	if err != nil {
		return 0, err
	}

	if err := tx.Commit(); err != nil {
		return 0, err
	}
	return clientID, nil
}

// ===== Kubernetes config + clients =====

func newKubeConfig() (*rest.Config, error) {
	// 1) in-cluster
	config, err := rest.InClusterConfig()
	if err == nil {
		return config, nil
	}

	// 2) kubeconfig
	kubeconfig := os.Getenv("KUBECONFIG")
	if kubeconfig == "" {
		if home := homedir.HomeDir(); home != "" {
			kubeconfig = filepath.Join(home, ".kube", "config")
		}
	}
	if kubeconfig == "" {
		return nil, fmt.Errorf("cannot init K8s config: no in-cluster config and no KUBECONFIG/ ~/.kube/config")
	}

	config, err = clientcmd.BuildConfigFromFlags("", kubeconfig)
	if err != nil {
		return nil, fmt.Errorf("build kubeconfig: %w", err)
	}
	return config, nil
}

// ===== Kubernetes log collector =====

func parseK8sTimestampLine(line string) (time.Time, string, error) {
	idx := strings.IndexByte(line, ' ')
	if idx == -1 {
		return time.Time{}, line, fmt.Errorf("invalid log line: no space")
	}
	tsStr := line[:idx]
	msg := line[idx+1:]
	ts, err := time.Parse(time.RFC3339Nano, tsStr)
	if err != nil {
		return time.Time{}, msg, err
	}
	return ts, msg, nil
}

// streamPodLogs อ่าน log จาก pod ตัวเดียว แล้วส่ง Envelope เข้า channel
func streamPodLogs(ctx context.Context, clientset *kubernetes.Clientset, namespace, podName string, out chan<- Envelope) {
	opts := &corev1.PodLogOptions{
		Follow:     true,
		Timestamps: true,
	}
	req := clientset.CoreV1().Pods(namespace).GetLogs(podName, opts)
	stream, err := req.Stream(ctx)
	if err != nil {
		log.Printf("failed to open log stream for pod %s: %v", podName, err)
		return
	}
	defer stream.Close()

	scanner := bufio.NewScanner(stream)
	for scanner.Scan() {
		select {
		case <-ctx.Done():
			return
		default:
		}

		raw := scanner.Text()
		_, msg, err := parseK8sTimestampLine(raw)
		if err != nil {
			msg = raw
		}

		msg = strings.TrimSpace(msg)
		if msg == "" {
			continue
		}
		if !strings.HasPrefix(msg, "{") {
			continue
		}

		var env Envelope
		if err := json.Unmarshal([]byte(msg), &env); err != nil {
			log.Printf("failed to unmarshal JSON event from pod %s: %v", podName, err)
			continue
		}
		out <- env
	}

	if err := scanner.Err(); err != nil && !errors.Is(err, context.Canceled) {
		log.Printf("log scanner error for pod %s: %v", podName, err)
	}
}

// startLogCollector: list pod ทั้งหมด แล้วสร้าง goroutine stream logs ต่อ pod + fan-in เข้า out
func startLogCollector(ctx context.Context, clientset *kubernetes.Clientset, out chan<- Envelope) {
	pods, err := clientset.CoreV1().Pods(kubeNamespace).List(ctx, metav1.ListOptions{
		LabelSelector: kubeLabelSelector,
	})
	if err != nil {
		log.Printf("failed to list pods in namespace=%s: %v", kubeNamespace, err)
		close(out)
		return
	}
	if len(pods.Items) == 0 {
		log.Printf("no pods found in namespace=%s with label=%s", kubeNamespace, kubeLabelSelector)
	}

	var wg sync.WaitGroup

	for _, pod := range pods.Items {
		podName := pod.Name
		log.Printf("starting log stream for pod %s", podName)
		wg.Add(1)
		go func(name string) {
			defer wg.Done()
			streamPodLogs(ctx, clientset, kubeNamespace, name, out)
		}(podName)
	}

	go func() {
		<-ctx.Done()
		log.Printf("log collector context canceled, waiting for streams to end")
		wg.Wait()
		close(out)
	}()
}

// ===== Event processing core (เขียน DB ตาม event) =====

func handleEvent(env Envelope) error {
	switch env.Event {
	case "READLINE":
		var p ReadlinePayload
		if err := json.Unmarshal(env.Payload, &p); err != nil {
			return err
		}
		log.Printf("[READLINE] %s", p.Text)
		return nil

	case "SETSTATE":
		var p SetStatePayload
		if err := json.Unmarshal(env.Payload, &p); err != nil {
			return err
		}
		clientID, err := ensureTrainingAndClient(p.FLTrainingID, p.PartitionID)
		if err != nil {
			return err
		}
		_, err = db.Exec(`
			INSERT INTO client_states (client_id, state)
			VALUES ($1, $2)
		`, clientID, p.State)
		return err

	case "CREATE_TRAINING_GRAPH":
		var p CreateTrainingGraphPayload
		if err := json.Unmarshal(env.Payload, &p); err != nil {
			return err
		}
		clientID, err := ensureTrainingAndClient(p.FLTrainingID, p.PartitionID)
		if err != nil {
			return err
		}
		_, err = db.Exec(`
			INSERT INTO training_graphs (
				client_id, server_round, optimizer, learning_rate, num_epochs, batch_size
			)
			VALUES ($1, $2, $3, $4, $5, $6)
			ON CONFLICT (client_id, server_round) DO UPDATE
			SET optimizer = EXCLUDED.optimizer,
				learning_rate = EXCLUDED.learning_rate,
				num_epochs = EXCLUDED.num_epochs,
				batch_size = EXCLUDED.batch_size
		`, clientID, p.ServerRound, p.Optimizer, p.LearningRate, p.NumEpochs, p.BatchSize)
		return err

	case "ADD_ONE_EPOCH_TRAINING_GRAPH_POINT":
		var p AddOneEpochTrainingGraphPointPayload
		if err := json.Unmarshal(env.Payload, &p); err != nil {
			return err
		}
		clientID, err := ensureTrainingAndClient(p.FLTrainingID, p.PartitionID)
		if err != nil {
			return err
		}
		var graphID int
		err = db.QueryRow(`
			SELECT id FROM training_graphs
			WHERE client_id = $1 AND server_round = $2
		`, clientID, p.ServerRound).Scan(&graphID)
		if err == sql.ErrNoRows {
			err = db.QueryRow(`
				INSERT INTO training_graphs (client_id, server_round)
				VALUES ($1, $2)
				RETURNING id
			`, clientID, p.ServerRound).Scan(&graphID)
		}
		if err != nil {
			return err
		}
		_, err = db.Exec(`
			INSERT INTO training_graph_points (
				graph_id, epoch, trained_batch, train_loss, val_loss, accuracy, epoch_elapsed_time
			)
			VALUES ($1, $2, $3, $4, $5, $6, $7)
			ON CONFLICT (graph_id, epoch) DO UPDATE
			SET trained_batch = EXCLUDED.trained_batch,
				train_loss = EXCLUDED.train_loss,
				val_loss = EXCLUDED.val_loss,
				accuracy = EXCLUDED.accuracy,
				epoch_elapsed_time = EXCLUDED.epoch_elapsed_time
		`,
			graphID,
			p.CurrentEpoch,
			p.TrainedBatch,
			p.TrainLoss,
			p.ValLoss,
			p.Accuracy,
			p.EpochTrainingElapsed,
		)
		return err

	case "CREATE_TESTING_GRAPH":
		var p CreateTestingGraphPayload
		if err := json.Unmarshal(env.Payload, &p); err != nil {
			return err
		}
		clientID, err := ensureTrainingAndClient(p.FLTrainingID, p.PartitionID)
		if err != nil {
			return err
		}
		_, err = db.Exec(`
			INSERT INTO testing_graphs (client_id)
			VALUES ($1)
			ON CONFLICT (client_id) DO NOTHING
		`, clientID)
		return err

	case "ADD_ONE_SERVER_ROUND_TESTING_GRAPH_POINT":
		var p AddOneServerRoundTestingGraphPointPayload
		if err := json.Unmarshal(env.Payload, &p); err != nil {
			return err
		}
		clientID, err := ensureTrainingAndClient(p.FLTrainingID, p.PartitionID)
		if err != nil {
			return err
		}
		var graphID int
		err = db.QueryRow(`
			SELECT id FROM testing_graphs
			WHERE client_id = $1
		`, clientID).Scan(&graphID)
		if err == sql.ErrNoRows {
			err = db.QueryRow(`
				INSERT INTO testing_graphs (client_id)
				VALUES ($1)
				RETURNING id
			`, clientID).Scan(&graphID)
		}
		if err != nil {
			return err
		}
		_, err = db.Exec(`
			INSERT INTO testing_graph_points (
				graph_id, server_round, criterion, batch_size, test_loss, accuracy
			)
			VALUES ($1, $2, $3, $4, $5, $6)
			ON CONFLICT (graph_id, server_round) DO UPDATE
			SET criterion = EXCLUDED.criterion,
				batch_size = EXCLUDED.batch_size,
				test_loss = EXCLUDED.test_loss,
				accuracy = EXCLUDED.accuracy
		`,
			graphID,
			p.ServerRound,
			p.Criterion,
			p.BatchSize,
			p.TestLoss,
			p.Accuracy,
		)
		return err

	default:
		log.Printf("unknown event type: %s", env.Event)
		return nil
	}
}

// ===== HTTP handlers (chi + swaggo) =====

// @Summary      Health check
// @Tags         health
// @Success      200 {string} string "ok"
// @Router       /health [get]
func healthHandler(w http.ResponseWriter, r *http.Request) {
	w.WriteHeader(http.StatusOK)
	fmt.Fprintln(w, "ok")
}

// @Summary      Ingest one training event manually (HTTP)
// @Tags         ingest
// @Accept       json
// @Produce      json
// @Param        event  body      Envelope  true  "Event envelope"
// @Success      200    {object}  map[string]string
// @Failure      400    {string}  string
// @Failure      500    {string}  string
// @Router       /ingest [post]
func ingestHandler(w http.ResponseWriter, r *http.Request) {
	var env Envelope
	if err := json.NewDecoder(r.Body).Decode(&env); err != nil {
		http.Error(w, "invalid JSON: "+err.Error(), http.StatusBadRequest)
		return
	}
	if err := handleEvent(env); err != nil {
		log.Printf("handleEvent error: %v", err)
		http.Error(w, "failed to handle event", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]string{"status": "ok"})
}

// @Summary      List federated trainings
// @Tags         trainings
// @Produce      json
// @Success      200  {array}   TrainingListItem
// @Failure      500  {string}  string
// @Router       /trainings [get]
func trainingsHandler(w http.ResponseWriter, r *http.Request) {
	rows, err := db.Query(`
		SELECT fl_training_id, created_at
		FROM fl_trainings
		ORDER BY created_at DESC
	`)
	if err != nil {
		http.Error(w, "db error", http.StatusInternalServerError)
		return
	}
	defer rows.Close()

	list := []TrainingListItem{}

	for rows.Next() {
		var t TrainingListItem
		if err := rows.Scan(&t.FLTrainingID, &t.CreatedAt); err != nil {
			http.Error(w, "db error", http.StatusInternalServerError)
			return
		}
		list = append(list, t)
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(list)
}

// trainingGraphsListHandler godoc
// @Summary      List training graphs (server_rounds) for one client
// @Tags         graphs
// @Produce      json
// @Param        fl_training_id query string true "FL training ID"
// @Param        partition_id   query int    true "Partition ID"
// @Success      200  {array}   TrainingGraphSummary
// @Failure      400  {string}  string
// @Failure      500  {string}  string
// @Router       /training-graphs [get]
func trainingGraphsListHandler(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	flID := q.Get("fl_training_id")
	partStr := q.Get("partition_id")

	if flID == "" || partStr == "" {
		http.Error(w, "missing params", http.StatusBadRequest)
		return
	}

	partitionID, err := strconv.Atoi(partStr)
	if err != nil {
		http.Error(w, "invalid partition_id", http.StatusBadRequest)
		return
	}

	// ดึง graph ทั้งหมดของ client นี้ (JOIN กับ training_clients)
	rows, err := db.Query(`
		SELECT g.id,
			   g.server_round,
			   g.optimizer,
			   g.learning_rate,
			   g.num_epochs,
			   g.batch_size,
			   g.created_at
		FROM training_graphs g
		JOIN training_clients c ON g.client_id = c.id
		WHERE c.fl_training_id = $1
		  AND c.partition_id   = $2
		ORDER BY g.server_round
	`, flID, partitionID)
	if err != nil {
		log.Printf("training graphs list query error: %v", err)
		http.Error(w, "db error", http.StatusInternalServerError)
		return
	}
	defer rows.Close()

	list := []TrainingGraphSummary{}

	for rows.Next() {
		var item TrainingGraphSummary
		var opt sql.NullString
		var lr sql.NullFloat64
		var numEpochs, batchSize sql.NullInt64

		if err := rows.Scan(
			&item.GraphID,
			&item.ServerRound,
			&opt,
			&lr,
			&numEpochs,
			&batchSize,
			&item.CreatedAt,
		); err != nil {
			log.Printf("training graphs list scan error: %v", err)
			http.Error(w, "db error", http.StatusInternalServerError)
			return
		}

		if opt.Valid {
			v := opt.String
			item.Optimizer = &v
		}
		if lr.Valid {
			v := lr.Float64
			item.LearningRate = &v
		}
		if numEpochs.Valid {
			v := int(numEpochs.Int64)
			item.NumEpochs = &v
		}
		if batchSize.Valid {
			v := int(batchSize.Int64)
			item.BatchSize = &v
		}

		list = append(list, item)
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(list)
}

// @Summary      List clients in a training
// @Tags         clients
// @Produce      json
// @Param        fl_training_id query string true "FL training ID"
// @Success      200  {array}   ClientListItem
// @Failure      400  {string}  string
// @Failure      500  {string}  string
// @Router       /clients [get]
func clientsHandler(w http.ResponseWriter, r *http.Request) {
	flID := r.URL.Query().Get("fl_training_id")
	if flID == "" {
		http.Error(w, "missing fl_training_id", http.StatusBadRequest)
		return
	}

	rows, err := db.Query(`
        SELECT id, partition_id, role, created_at, last_seen_at
        FROM training_clients
        WHERE fl_training_id = $1
        ORDER BY partition_id
    `, flID)
	if err != nil {
		log.Printf("clients query error: %v", err)
		http.Error(w, "db error", http.StatusInternalServerError)
		return
	}
	defer rows.Close()

	list := []ClientListItem{}

	for rows.Next() {
		var c ClientListItem
		var role sql.NullString

		if err := rows.Scan(&c.ID, &c.PartitionID, &role, &c.CreatedAt, &c.LastSeenAt); err != nil {
			log.Printf("clients scan error: %v", err)
			http.Error(w, "db error", http.StatusInternalServerError)
			return
		}

		if role.Valid {
			v := role.String
			c.Role = &v
		}

		list = append(list, c)
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(list)
}

// @Summary      Get training graph points for one client and server_round
// @Tags         graphs
// @Produce      json
// @Param        fl_training_id query string true "FL training ID"
// @Param        partition_id   query int    true "Partition ID"
// @Param        server_round   query int    true "Server round"
// @Success      200  {array}   TrainingGraphPoint
// @Failure      400  {string}  string
// @Failure      404  {string}  string
// @Failure      500  {string}  string
// @Router       /training-graph [get]
func trainingGraphHandler(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	flID := q.Get("fl_training_id")
	partStr := q.Get("partition_id")
	roundStr := q.Get("server_round")

	if flID == "" || partStr == "" || roundStr == "" {
		http.Error(w, "missing params", http.StatusBadRequest)
		return
	}

	partitionID, err := strconv.Atoi(partStr)
	if err != nil {
		http.Error(w, "invalid partition_id", http.StatusBadRequest)
		return
	}
	serverRound, err := strconv.Atoi(roundStr)
	if err != nil {
		http.Error(w, "invalid server_round", http.StatusBadRequest)
		return
	}

	var clientID int
	err = db.QueryRow(`
		SELECT id FROM training_clients
		WHERE fl_training_id = $1 AND partition_id = $2
	`, flID, partitionID).Scan(&clientID)
	if err == sql.ErrNoRows {
		http.Error(w, "client not found", http.StatusNotFound)
		return
	}
	if err != nil {
		http.Error(w, "db error", http.StatusInternalServerError)
		return
	}

	var graphID int
	err = db.QueryRow(`
		SELECT id FROM training_graphs
		WHERE client_id = $1 AND server_round = $2
	`, clientID, serverRound).Scan(&graphID)
	if err == sql.ErrNoRows {
		http.Error(w, "graph not found", http.StatusNotFound)
		return
	}
	if err != nil {
		http.Error(w, "db error", http.StatusInternalServerError)
		return
	}

	rows, err := db.Query(`
		SELECT epoch, trained_batch, train_loss, val_loss, accuracy, epoch_elapsed_time
		FROM training_graph_points
		WHERE graph_id = $1
		ORDER BY epoch
	`, graphID)
	if err != nil {
		http.Error(w, "db error", http.StatusInternalServerError)
		return
	}
	defer rows.Close()

	points := []TrainingGraphPoint{}

	for rows.Next() {
		var p TrainingGraphPoint
		var trainLoss, valLoss, acc, elapsed sql.NullFloat64
		if err := rows.Scan(&p.Epoch, &p.TrainedBatch, &trainLoss, &valLoss, &acc, &elapsed); err != nil {
			http.Error(w, "db error", http.StatusInternalServerError)
			return
		}
		if trainLoss.Valid {
			v := trainLoss.Float64
			p.TrainLoss = &v
		}
		if valLoss.Valid {
			v := valLoss.Float64
			p.ValLoss = &v
		}
		if acc.Valid {
			v := acc.Float64
			p.Accuracy = &v
		}
		if elapsed.Valid {
			v := elapsed.Float64
			p.EpochElapsedTime = &v
		}
		points = append(points, p)
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(points)
}

// @Summary      Get testing graph points for one client across server rounds
// @Tags         graphs
// @Produce      json
// @Param        fl_training_id query string true "FL training ID"
// @Param        partition_id   query int    true "Partition ID"
// @Success      200  {array}   TestingGraphPoint
// @Failure      400  {string}  string
// @Failure      404  {string}  string
// @Failure      500  {string}  string
// @Router       /testing-graph [get]
func testingGraphHandler(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	flID := q.Get("fl_training_id")
	partStr := q.Get("partition_id")

	if flID == "" || partStr == "" {
		http.Error(w, "missing params", http.StatusBadRequest)
		return
	}

	partitionID, err := strconv.Atoi(partStr)
	if err != nil {
		http.Error(w, "invalid partition_id", http.StatusBadRequest)
		return
	}

	var clientID int
	err = db.QueryRow(`
		SELECT id FROM training_clients
		WHERE fl_training_id = $1 AND partition_id = $2
	`, flID, partitionID).Scan(&clientID)
	if err == sql.ErrNoRows {
		http.Error(w, "client not found", http.StatusNotFound)
		return
	}
	if err != nil {
		http.Error(w, "db error", http.StatusInternalServerError)
		return
	}

	var graphID int
	err = db.QueryRow(`
		SELECT id FROM testing_graphs
		WHERE client_id = $1
	`, clientID).Scan(&graphID)
	if err == sql.ErrNoRows {
		http.Error(w, "testing graph not found", http.StatusNotFound)
		return
	}
	if err != nil {
		http.Error(w, "db error", http.StatusInternalServerError)
		return
	}

	rows, err := db.Query(`
		SELECT server_round, criterion, batch_size, test_loss, accuracy
		FROM testing_graph_points
		WHERE graph_id = $1
		ORDER BY server_round
	`, graphID)
	if err != nil {
		http.Error(w, "db error", http.StatusInternalServerError)
		return
	}
	defer rows.Close()

	points := []TestingGraphPoint{}

	for rows.Next() {
		var p TestingGraphPoint
		var criterion sql.NullString
		var batchSize sql.NullInt64
		var testLoss, acc sql.NullFloat64

		if err := rows.Scan(&p.ServerRound, &criterion, &batchSize, &testLoss, &acc); err != nil {
			http.Error(w, "db error", http.StatusInternalServerError)
			return
		}

		if criterion.Valid {
			v := criterion.String
			p.Criterion = &v
		}
		if batchSize.Valid {
			v := int(batchSize.Int64)
			p.BatchSize = &v
		}
		if testLoss.Valid {
			v := testLoss.Float64
			p.TestLoss = &v
		}
		if acc.Valid {
			v := acc.Float64
			p.Accuracy = &v
		}

		points = append(points, p)
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(points)
}

// @Summary      Node usage (CPU/Memory allocatable + used)
// @Description  ดึง allocatable จาก Node.Status + used จาก metrics-server (ถ้ามี)
// @Tags         metrics
// @Produce      json
// @Success      200  {array}   NodeUsage
// @Failure      503  {string}  string
// @Failure      500  {string}  string
// @Router       /node-metrics [get]
func nodeMetricsHandler(w http.ResponseWriter, r *http.Request) {
	if kubeClient == nil {
		http.Error(w, "kubernetes client not initialized", http.StatusServiceUnavailable)
		return
	}

	ctx := r.Context()

	// ดึง node objects ก่อน (allocatable)
	nodeList, err := kubeClient.CoreV1().Nodes().List(ctx, metav1.ListOptions{})
	if err != nil {
		http.Error(w, "failed to list nodes", http.StatusInternalServerError)
		return
	}

	// map ชื่อ node -> usage dto
	nodes := map[string]*NodeUsage{}

	for _, n := range nodeList.Items {
		cpuAllocQ := n.Status.Allocatable[corev1.ResourceCPU]
		memAllocQ := n.Status.Allocatable[corev1.ResourceMemory]

		nodes[n.Name] = &NodeUsage{
			Node:          n.Name,
			AllocCPU_m:    cpuAllocQ.MilliValue(), // milli cores
			AllocMemBytes: memAllocQ.Value(),      // bytes
		}
	}

	// ถ้ามี metrics-client → ดึง usage จาก metrics-server (สด ๆ)
	if metricsClient != nil {
		mList, err := metricsClient.MetricsV1beta1().NodeMetricses().List(ctx, metav1.ListOptions{})
		if err != nil {
			log.Printf("warning: cannot get node metrics from metrics-server: %v", err)
		} else {
			for _, m := range mList.Items {
				entry, ok := nodes[m.Name]
				if !ok {
					// เผื่อ metrics มี node ใหม่ที่ list nodes ยังไม่เห็น
					entry = &NodeUsage{Node: m.Name}
					nodes[m.Name] = entry
				}
				if cpuQ, ok := m.Usage[corev1.ResourceCPU]; ok {
					entry.CPU_m = cpuQ.MilliValue()
				}
				if memQ, ok := m.Usage[corev1.ResourceMemory]; ok {
					entry.MemoryBytes = memQ.Value()
				}
			}
		}
	} else {
		log.Print("metrics client is nil, usage fields will be zero")
	}

	// แปลง map -> slice
	result := make([]NodeUsage, 0, len(nodes))
	for _, v := range nodes {
		result = append(result, *v)
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(result)
}

// ===== main =====

func main() {
	initDB()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	events := make(chan Envelope, 1000)

	// init kube + metrics clients
	cfg, err := newKubeConfig()
	if err != nil {
		log.Printf("WARNING: could not init Kubernetes config, log collector & node metrics disabled: %v", err)
	} else {
		kubeClient, err = kubernetes.NewForConfig(cfg)
		if err != nil {
			log.Printf("WARNING: could not init Kubernetes client: %v", err)
		} else {
			startLogCollector(ctx, kubeClient, events)

			go func() {
				for env := range events {
					if err := handleEvent(env); err != nil {
						log.Printf("handleEvent error: %v", err)
					}
				}
				log.Printf("event consumer stopped")
			}()
		}

		metricsClient, err = metricsclientset.NewForConfig(cfg)
		if err != nil {
			log.Printf("WARNING: could not init metrics client: %v", err)
		}
	}

	r := chi.NewRouter()
	r.Use(middleware.Logger)
	r.Use(middleware.Recoverer)
	// CORS สำหรับ dev: allow frontend ที่รันบน Vite
	r.Use(cors.Handler(cors.Options{
		AllowedOrigins: []string{
			"http://localhost:5173",
			"http://127.0.0.1:5173",
		},
		AllowedMethods: []string{
			"GET", "POST", "PUT", "DELETE", "OPTIONS",
		},
		AllowedHeaders: []string{
			"Accept", "Authorization", "Content-Type", "X-CSRF-Token",
		},
		ExposedHeaders:   []string{"Link"},
		AllowCredentials: true,
		MaxAge:           300, // วินาที
	}))
	r.Get("/health", healthHandler)
	r.Get("/swagger/*", httpSwagger.WrapHandler)

	r.Route("/api/v1", func(api chi.Router) {
		api.Post("/ingest", ingestHandler)

		api.Get("/trainings", trainingsHandler)
		api.Get("/clients", clientsHandler)

		api.Get("/training-graphs", trainingGraphsListHandler)
		api.Get("/training-graph", trainingGraphHandler)
		api.Get("/testing-graph", testingGraphHandler)

		api.Get("/node-metrics", nodeMetricsHandler)
	})

	addr := ":8080"
	log.Printf("listening on %s", addr)
	if err := http.ListenAndServe(addr, r); err != nil {
		log.Fatalf("server error: %v", err)
	}
}

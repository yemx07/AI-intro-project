#include <iostream>
#include <string>
using namespace std;
const long long INF = 1LL<<60;

template <class T>
class VecList{
    private:
        int capacity;
        int length;
        T* arr;
        void doubleListSize(){
            T* oldArr = arr;
            capacity = 2 * capacity;
            arr = new T[capacity];
            for(int i = 0; i < length; i++) arr[i] = oldArr[i];
            delete[] oldArr;
        }
    public:
        VecList(){
            length = 0;
            capacity = 100;
            arr = new T[capacity];
        }
        VecList(T* a, int n){
            length = n;
            capacity = 100 + 2 * n;
            arr = new T[capacity];
            for(int i = 0; i < n; i++) arr[i] = a[i];
        }
        //深拷贝构造
        VecList(const VecList<T>& other){
            length = other.length;
            capacity = other.capacity;
            arr = new T[capacity];
            for(int i = 0; i < length; i++) arr[i] = other.arr[i];
        }
        //重构赋值运算符
        VecList<T>& operator=(const VecList<T>& other){
            if(this == &other) return *this;
            delete[] arr;
            length = other.length;
            capacity = other.capacity;
            arr = new T[capacity];
            for(int i = 0; i < length; i++) arr[i] = other.arr[i];
            return *this;
        }
        ~VecList(){
            delete[] arr;
        }
        int getLength(){
            return length;
        }
        bool isEmpty(){
            return length == 0;
        }
        //清空向量表，但不反复删除/申请空间
        void clear(){
            length = 0;
        }
        void insertEleAtPos(int i, T x){
            if(length == capacity) doubleListSize();
            if(i > length || i < 0) throw "Illegal position";
            for(int j = length; j > i; j--) arr[j] = arr[j-1];
            arr[i] = x;
            length++;
        }
        T deleteEleAtPos(int i){
            if(i >= length || i < 0) throw "Illegal position";
            T tmp = arr[i];
            for(int j = i; j < length - 1; j++) arr[j] = arr[j+1];
            length--;
            return tmp;
        }
        void setEleAtPos(int i, T x){
            if(i >= length || i < 0) throw "Illegal position";
            arr[i] = x;
        }
        T getEleAtPos(int i){
            if(i >= length || i < 0) throw "Illegal position";
            return arr[i];
        }
        //返回Path的引用，避免大量数据复制
        T& refEleAtPos(int i){
            if(i >= length || i < 0) throw "Illegal position";
            return arr[i];
        }
        int locateEle(T x){
            for(int i = 0; i < length; i++)
                if(arr[i] == x) return i;
            return -1;
        }
        void insertLast(T x){
            insertEleAtPos(length, x);
        }
        void printList(){
            for(int i = 0; i < length; i++) cout << arr[i] << " ";
        }
};

template <class T>
struct DNode{
    T data;
    DNode<T>* next;
};

template <class T>
class LinkStack{
    private:
        DNode<T>* top;
        int length;
    public:
        LinkStack(){
            top = NULL;
            length = 0;
        }
        ~LinkStack(){
            while(top != NULL){
                DNode<T>* tmp = top;
                top = top->next;
                delete tmp;
            }
        }
        int getLength(){ return length; }
        bool isEmpty(){ return length == 0; }
        void push(T x){
            DNode<T>* tmp = new DNode<T>;
            tmp->data = x;
            tmp->next = top;
            top = tmp;
            length++;
        }
        T pop(){
            if(length == 0) throw "Stack Empty!";
            DNode<T>* tmp = top;
            top = top->next;
            T tmpData = tmp->data;
            delete tmp;
            length--;
            return tmpData;
        }
        T getTop(){
            if(length == 0) throw "Stack Empty!";
            return top->data;
        }
};

struct Path{
    VecList<int> nodes;
    long long dist;
    Path(){
        dist = 0;
    }
};

class kSolver{
    private:
        int n;// 顶点数
        int** W; // 邻接矩阵
        VecList<string> names;//顶点顺序表
        bool* banned;// 全局黑名单
        int  maxTrans;// 当前的中继点上限

        /* 临时生效的屏蔽标记 */
        bool*  globalBan;// 本次查询的黑名单（对s和t豁免）
        bool*  nodeBan;// globalBan 再并上root上除了分岔点的点
        bool** edgeBan;// 本次 spur 搜索要屏蔽的边

        long long* dist;
        int*  prevNode;
        bool* isInS;

        /*分层 DP ：f[h][v] = 恰好用 h 条边到达 v 的最小权 */
        long long** f;
        int** prevH;

        /* 受限最短路 Dijkstra*/
        bool dijkstra(int s, int t, Path& out){
            for(int i = 0; i < n; i++){
                dist[i] = INF;
                prevNode[i] = -1;
                isInS[i] = false;
            }
            dist[s] = 0;

            for(int it = 0; it < n; it++){

                int u = -1;
                for(int v = 0; v < n; v++){
                    if(isInS[v] || dist[v] == INF) continue;
                    if(u == -1 || dist[v] < dist[u]) u = v;
                }
                if(u == -1) break;// 剩下的点都不可达
                isInS[u] = true;
                if(u == t) break;// 终点已确定，可以提前退出

                for(int v = 0; v < n; v++){
                    if(W[u][v] <= 0) continue;// 没有边
                    if(nodeBan[v] || edgeBan[u][v]) continue; // 被屏蔽
                    long long nd = dist[u] + W[u][v];
                    if(nd < dist[v]){
                        dist[v] = nd;
                        prevNode[v] = u;
                    }
                }
            }

            if(dist[t] == INF) return false;
            /* 用链栈把 prev 链反转成正序 */
            LinkStack<int> st;
            int cur = t;
            while(cur != -1){
                st.push(cur);
                cur = prevNode[cur];
            }
            out.nodes.clear();
            while(!st.isEmpty()) out.nodes.insertLast(st.pop());
            out.dist = dist[t];
            return true;
        }


        /*分层 DP，恰好 h 条边的 Bellman-Ford
           f[h][v] = min{ f[h-1][u] + W[u][v] }
           答案 = min{ f[h][t] : 0 <= h <= budget }*/
        bool bellmanFordDP(int s, int t, int budget, Path& out){
            for(int h = 0; h <= budget; h++)
                for(int v = 0; v < n; v++){
                    f[h][v] = INF;
                    prevH[h][v] = -1;
                }
            f[0][s] = 0;

            for(int h = 1; h <= budget; h++){
                for(int v = 0; v < n; v++) f[h][v] = INF;
                for(int u = 0; u < n; u++){
                    if(f[h-1][u] == INF) continue;
                    for(int v = 0; v < n; v++){
                        if(W[u][v] <= 0) continue;
                        if(nodeBan[v] || edgeBan[u][v]) continue;
                        long long nd = f[h-1][u] + W[u][v];
                        if(nd < f[h][v]){
                            f[h][v] = nd;
                            prevH[h][v] = u;
                        }
                    }
                }
            }

            /* 在所有层里挑一个最优的 */
            int bestH = -1;
            for(int h = 0; h <= budget; h++){
                if(f[h][t] == INF) continue;
                if(bestH == -1 || f[h][t] < f[bestH][t]) bestH = h;
            }
            if(bestH == -1) return false;

            /* 沿 prevH 一层层往回走 */
            LinkStack<int> st;
            int cur = t, h = bestH;
            st.push(cur);
            while(h > 0){
                cur = prevH[h][cur];
                st.push(cur);
                h--;
            }
            out.nodes.clear();
            while(!st.isEmpty()) out.nodes.insertLast(st.pop());
            out.dist = f[bestH][t];
            return true;
        }

        /*
            budget < 0  ：不限边数
            budget >= 0 ：最多走 budget 条边
            先跑 Dijkstra，
            若它的边数已经 <= budget，它本身就是带约束最优解，不必进 DP。
        */
        bool shortestPath(int s, int t, int budget, Path& out){
            if(budget < 0){
                return dijkstra(s, t, out);
            }
            Path tmp;
            if(dijkstra(s, t, tmp) && (tmp.nodes.getLength() - 1) <= budget){
                out = tmp;
                return true;
            }
            return bellmanFordDP(s, t, budget, out);
        }


        /* 两条路径的顶点序列是否完全相同（用于去重） */
        bool samePath(VecList<int>& a, VecList<int>& b){
            if(a.getLength() != b.getLength()) return false;
            for(int i = 0; i < a.getLength(); i++)
                if(a.getEleAtPos(i) != b.getEleAtPos(i)) return false;
            return true;
        }

        /* 候选池里是否已经有这条路径 */
        bool containsPath(VecList<Path>& list, Path& p){
            for(int i = 0; i < list.getLength(); i++){
                Path& q = list.refEleAtPos(i);
                if(samePath(q.nodes, p.nodes)) return true;
            }
            return false;
        }

        /* 候选路径比较：只比长度 */
        bool better(Path& a, Path& b){
            return a.dist < b.dist;
        }

        /* 输出前按总长度做一次稳定插入排序。*/
        void sortResult(VecList<Path>& A){
            for(int i = 1; i < A.getLength(); i++){
                Path key = A.getEleAtPos(i);
                int j = i - 1;
                while(j >= 0 && better(key, A.refEleAtPos(j))){
                    A.setEleAtPos(j + 1, A.getEleAtPos(j));
                    j--;
                }
                A.setEleAtPos(j + 1, key);
            }
        }

        /* 按输出格式打印结果 */
        void printResult(VecList<Path>& A){
            cout << "There are " << A.getLength() << " paths." << endl;
            for(int i = 0; i < A.getLength(); i++){
                Path& p = A.refEleAtPos(i);
                cout << "Path " << i << ": ";
                for(int j = 0; j < p.nodes.getLength(); j++){
                    if(j > 0) cout << " -> ";
                    cout << names.getEleAtPos(p.nodes.getEleAtPos(j));
                }
                cout << ", distance = " << p.dist << endl;
            }
        }

        /* 把本次 spur 搜索中禁用的边全部复位 */
        void resetEdgeBan(int* bU, int* bV, int cnt){
            for(int i = 0; i < cnt; i++){
                edgeBan[bU[i]][bV[i]] = false;
                edgeBan[bV[i]][bU[i]] = false;
            }
        }
    public:
        kSolver(int nv){
            n = nv;
            maxTrans = -1;

            W = new int*[n];
            for(int i = 0; i < n; i++){
                W[i] = new int[n];
                for(int j = 0; j < n; j++) W[i][j] = 0;
            }

            banned    = new bool[n];
            globalBan = new bool[n];
            nodeBan   = new bool[n];
            for(int i = 0; i < n; i++){
                banned[i] = false;
                globalBan[i] = false;
                nodeBan[i] = false;
            }

            edgeBan = new bool*[n];
            for(int i = 0; i < n; i++){
                edgeBan[i] = new bool[n];
                for(int j = 0; j < n; j++) edgeBan[i][j] = false;
            }

            dist = new long long[n];
            prevNode = new int[n];
            isInS = new bool[n];

            /* 分层 DP 最多需要 n 层（简单路径边数 <= n-1）*/
            f = new long long*[n + 1];
            prevH = new int*[n + 1];
            for(int h = 0; h <= n; h++){
                f[h] = new long long[n];
                prevH[h] = new int[n];
            }
        }

        ~kSolver(){
            for(int i = 0; i < n; i++) delete[] W[i];
            delete[] W;
            for(int i = 0; i < n; i++) delete[] edgeBan[i];
            delete[] edgeBan;
            for(int h = 0; h <= n; h++){
                delete[] f[h];
                delete[] prevH[h];
            }
            delete[] f;
            delete[] prevH;
            delete[] banned;
            delete[] globalBan;
            delete[] nodeBan;
            delete[] dist;
            delete[] prevNode;
            delete[] isInS;
        }

        /* 顶点名按读入顺序编号，第 i 个读入的名字就是顶点 i */
        void setName(const string& s){
            names.insertLast(s);
        }
        /*获取顶点的角标*/
        int indexOf(const string& s){
            for(int i = 0; i < names.getLength(); i++)
                if(names.getEleAtPos(i) == s) return i;
            return -1;
        }

        /* 添加无向边 */
        void addEdge(int u, int v, int w){
            if(u < 0 || v < 0 || u >= n || v >= n) return;
            if(w <= 0) return;
            if(W[u][v] == 0 || w < W[u][v]){
                W[u][v] = w;
                W[v][u] = w;
            }
        }

        void setBanned(int v, bool b){
            if(v >= 0 && v < n) banned[v] = b;
        }

        void setMaxTrans(int y){
            maxTrans = y;
        }

        /* --------------------------------------------------------------------
           核心：Yen 算法求 k 条最短简单路径，并直接输出
           -------------------------------------------------------------------- */
        void runPaths(int s, int t, int k){
            /* 起点终点非法或 k 不合理 */
            if(s < 0 || t < 0 || k <= 0){
                cout << "\nThere are 0 paths." << endl;
                return;
            }

            /* 特殊情况：s == t。长度 0 的空路径是合法简单路径，按 1 条输出 */
            if(s == t){
                VecList<Path> A;
                Path p;
                p.nodes.insertLast(s);
                p.dist = 0;
                A.insertLast(p);
                printResult(A);
                return;
            }

            /* 允许的最大边数 H：中继点个数 = 边数 - 1，且简单路径最多 n-1 条边 */
            int H;
            if(maxTrans < 0){
                H = -1;
            }else{
                H = maxTrans + 1;
                if(H > n - 1) H = n - 1;
                if(H < 1) H = 1;
            }

            /* 全局屏蔽：黑名单顶点不能作为中继点（s、t 豁免） */
            for(int v = 0; v < n; v++){
                globalBan[v] = banned[v] && v != s && v != t;
                nodeBan[v] = globalBan[v];
            }
            for(int i = 0; i < n; i++){
                for(int j = 0; j < n; j++) edgeBan[i][j] = false;}
            /*第一条*/
            Path first;
            if(!shortestPath(s, t, H, first)){
                cout << "\nThere are 0 paths." << endl;
                return;
            }
            VecList<Path> A;// 已确定的结果，A[0] 最短，依次递增
            VecList<Path> B;// 候选池
            A.insertLast(first);

            /* 记录本次 spur 搜索禁用过的边，用完只复位这些*/
            int* bU = new int[k + 1];
            int* bV = new int[k + 1];

            /*迭代求第 2到k 条 */
            for(int iter = 1; iter < k; iter++){
                Path prev = A.getEleAtPos(iter - 1);
                int L = prev.nodes.getLength();

                /* 枚举 prev 上的每一个"岔开位置" i */
                for(int i = 0; i + 1 < L; i++){
                    int spurNode = prev.nodes.getEleAtPos(i);
                    /* root 段的长度 */
                    long long rootDist = 0;
                    for(int j = 0; j < i; j++){
                        int a = prev.nodes.getEleAtPos(j);
                        int b = prev.nodes.getEleAtPos(j + 1);
                        rootDist += W[a][b];
                    }
                    /* 屏蔽边*/
                    int ec = 0;
                    for(int pi = 0; pi < A.getLength(); pi++){
                        Path& p = A.refEleAtPos(pi);
                        if(p.nodes.getLength() <= i + 1) continue;
                        bool samePrefix = true;
                        for(int j = 0; j <= i; j++){
                            if(p.nodes.getEleAtPos(j) != prev.nodes.getEleAtPos(j)){
                                samePrefix = false;
                                break;
                            }
                        }
                        if(!samePrefix) continue;
                        int a = p.nodes.getEleAtPos(i);
                        int b = p.nodes.getEleAtPos(i + 1);
                        if(!edgeBan[a][b]){
                            edgeBan[a][b] = true;
                            edgeBan[b][a] = true;
                            bU[ec] = a;
							bV[ec] = b;
                            ec++;
                        }
                    }

                    /* 屏蔽点 */
                    for(int v = 0; v < n; v++) nodeBan[v] = globalBan[v];
                    for(int j = 0; j < i; j++)
                        nodeBan[prev.nodes.getEleAtPos(j)] = true;

                    /* 剩余边数预算：root 已用 i 条边 */
                    int budget = (H < 0) ? -1 : (H - i);

                    if(budget != 0){
                        Path sp;
                        if(shortestPath(spurNode, t, budget, sp)){
                            /*拼接：root 全文 + spur 去掉首点 */
                            Path cand;
                            for(int j = 0; j <= i; j++)
                                cand.nodes.insertLast(prev.nodes.getEleAtPos(j));
                            for(int j = 1; j < sp.nodes.getLength(); j++)
                                cand.nodes.insertLast(sp.nodes.getEleAtPos(j));
                            cand.dist = rootDist + sp.dist;

                            /*去重后放入候选池 */
                            if(!containsPath(A, cand) && !containsPath(B, cand))
                                B.insertLast(cand);
                        }
                    }

                    /* 复位本次屏蔽的边 */
                    resetEdgeBan(bU, bV, ec);
                }

                if(B.isEmpty()) break;

                /* 从候选池取最短的一条 */
                int bestIdx = 0;
                for(int j = 1; j < B.getLength(); j++)
                    if(better(B.refEleAtPos(j), B.refEleAtPos(bestIdx))) bestIdx = j;

                Path best = B.getEleAtPos(bestIdx);
                B.deleteEleAtPos(bestIdx);
                A.insertLast(best);
            }

            sortResult(A);
            printResult(A);

            delete[] bU;
            delete[] bV;
        }
};

int main(){
    int m, n;
    if(!(cin >> m >> n)) return 0;

    kSolver solver(m);

    string name;
    for(int i = 0; i < m; i++){
        cin >> name;
        solver.setName(name);
    }

    for(int i = 0; i < n; i++){
        string s1, s2;
        int w;
        cin >> s1 >> s2 >> w;
        int u = solver.indexOf(s1);
        int v = solver.indexOf(s2);
        solver.addEdge(u, v, w);
    }

    while(true){

        cout << "\nPlease enter your next request." << endl;
        cout << "Options include: ban X, unban X, maxTrans Y, paths A B k, quit." << endl;

        string op;
        if(!(cin >> op)) break;
        if(op == "quit") break;

        if(op == "ban"){
            string x;
            cin >> x;
            solver.setBanned(solver.indexOf(x), true);
        }
        else if(op == "unban"){
            string x;
            cin >> x;
            solver.setBanned(solver.indexOf(x), false);
        }
        else if(op == "maxTrans"){
            int y;
            cin >> y;
            solver.setMaxTrans(y);
        }
        else if(op == "paths"){
            string s1, s2;
            int k;
            cin >> s1 >> s2 >> k;
            solver.runPaths(solver.indexOf(s1), solver.indexOf(s2), k);
        }
    }

    return 0;
}

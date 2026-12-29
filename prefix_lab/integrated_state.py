"""Optional τ-bench-only state and confirmation controller. No access to the private task or database."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import json
import re
from integrated_agent import canonical,sha_request,clock,ms
from integrated_history import documents,encode,safe,msg,ASSIST,GEN
from data import dump

READ={"retail":{"find_user_id_by_email","find_user_id_by_name_zip","get_order_details",
       "get_user_details","get_product_details","list_all_product_types"},
      "airline":{"get_user_details","get_reservation_details","list_all_airports",
       "search_direct_flight","search_onestop_flight"}}
NONWRITES={"respond","calculate","think","transfer_to_human_agents"}
WRITES={"retail":{"cancel_pending_order","exchange_delivered_order_items","modify_pending_order_address",
        "modify_pending_order_items","modify_pending_order_payment","modify_user_address","return_delivered_order_items"},
        "airline":{"book_reservation","cancel_reservation","send_certificate","update_reservation_baggages",
                   "update_reservation_flights","update_reservation_passengers"}}
assert all(not READ[d]&WRITES[d] for d in READ)
AUTH={"find_user_id_by_email","find_user_id_by_name_zip"}
YES=re.compile(r"^(?:yes(?:[, .]+(?:please|proceed|go ahead|i (?:confirm|approve|agree)|that's correct|please proceed))?|i (?:confirm|approve))(?:[!., ]*)$",re.I)
def approved(text):return bool(YES.fullmatch(text.strip()))

def is_error(text):
    return str(text).strip().lower().startswith(("error","unknown action"))

def normalized(obj):
    return " ".join(str(obj).casefold().strip().split())

def mentioned(texts,value):
    if not isinstance(value,str) or not value.strip():return False
    pat=r"(?<![\w@.])"+re.escape(normalized(value))+r"(?![\w@])"
    return any(re.search(pat,normalized(text)) is not None for text in texts)

def as_data(text):
    try:
        obj=json.loads(text)
        return obj if isinstance(obj,dict) else {}
    except (TypeError,ValueError,RecursionError):return {}


@dataclass(frozen=True)
class Proposal:
    name:str
    payload:str
    rev:int
    digest:str
    @classmethod
    def new(cls,n,a,v):
        packed=canonical(a)
        return cls(n,packed,v,sha_request(canonical([n,a,v])))
    def restore(self):
        return self.name,json.loads(self.payload)
    def preview(self):
        # Do not let executable template markers from a value alter message boundaries.
        return safe("Please review this change: "+self.name.replace("_"," ")+". Details: "+self.payload+
                    ". Reply yes to approve exactly this change or no to decline.")


class Evidence:
    def __init__(self,d):
        self.d=d
        policy,names,schemas=documents(d)
        assert set(names)==READ[d]|WRITES[d]|(NONWRITES-{"respond"})
        self.spec={k:json.loads(s)["function"]["parameters"] for k,s in zip(names,schemas)}
        self.current_user=None
        self.auth=None
        self.users=[]
        self.receipts={}
        self.profile={}
        self.done=set()
        self.rev=0
        self.pending=None
        self.ready=None
        self.last_hash=None
        self.last_user_hash=None
        self.last_name=None
        self.last_failed=False
        self.streak=0
        self.repeat_user=0
        self.reject_recent=False
        self.notes=Counter()

    def hear(self,text):
        self.users.append(text)
        code=sha_request(normalized(text))
        self.repeat_user=self.repeat_user+1 if self.last_user_hash==code else 1
        self.last_user_hash=code
        self.ready=None
        self.reject_recent=False
        if self.pending:
            vote=self.pending
            self.pending=None
            if approved(text) and self.rev==vote.rev:
                self.ready=vote
            else:
                self.notes["not_approved"]+=1
                self.reject_recent=True

    def successful_auth(self,name,args):
        if name not in AUTH:return False
        required=self.spec[name].get("required",[])
        return bool(required and all(mentioned(self.users,args.get(k)) for k in required))

    def receipt(self,n,a,text):
        if n=="respond":
            self.hear(text)
            return
        if is_error(text):
            self.notes["tool_error"]+=1
            return
        state=as_data(text)
        if n in AUTH:
            if self.successful_auth(n,a):
                user=str(text).strip()
                if not self.auth or self.auth==user:
                    self.current_user=self.auth=user
                else:self.notes["identity_conflict"]+=1
        if n=="get_user_details":
            user=a.get("user_id")
            if user and isinstance(user,str) and (user==self.auth if self.d=="retail" else mentioned(self.users,user)):
                if not self.current_user or self.current_user==user:
                    self.current_user=user
                    self.profile=state
        if n in ("get_order_details","get_reservation_details"):
            field="order_id" if n=="get_order_details" else "reservation_id"
            key=a.get(field)
            if isinstance(key,str) and state.get(field)==key:
                self.receipts[key]=state
                if self.d=="airline" and not self.current_user:
                    who=state.get("user_id")
                    if who and mentioned(self.users,who):
                        self.current_user=who
        if n in WRITES[self.d]:
            self.rev+=1
            self.done.add(sha_request(canonical([n,a])))
            self.notes["write_ok"]+=1
            for ident in ("order_id","reservation_id"):
                key=a.get(ident)
                if key and isinstance(key,str):
                    if state.get(ident)==key:self.receipts[key]=state
                    else:self.receipts.pop(key,None)

    def validate(self,n,a):
        if n not in WRITES[self.d] or not isinstance(a,dict):return "unsupported"
        fields=self.spec[n]
        if set(fields.get("required",[]))-set(a) or set(a)-set(fields.get("properties",{})):
            return "schema"
        for key,v in a.items():
            s=fields["properties"][key]
            if v is None or (isinstance(v,str) and not v.strip()):return "missing"
            if s.get("enum") and v not in s["enum"]:return "enum"
            allowed=dict(string=(str,),array=(list,),object=(dict,),boolean=(bool,),
                         integer=(int,),number=(int,float)).get(s.get("type"))
            if allowed and type(v) not in allowed:return "schema"
        if sha_request(canonical([n,a])) in self.done:return "duplicate"
        if self.d=="retail" and not self.auth:return "auth"
        if not self.current_user:return "user"
        if "user_id" in a and a["user_id"]!=self.current_user:return "identity"
        for ident in ("order_id","reservation_id"):
            if ident not in a:continue
            obj=self.receipts.get(a[ident])
            if not obj:return "receipt"
            if obj.get("user_id")!=self.current_user:return "identity"
            if self.d=="retail":
                if "pending" in n and obj.get("status")!="pending":return "status"
                if "delivered" in n and obj.get("status")!="delivered":return "status"
            if self.d=="airline":
                if n=="update_reservation_flights" and obj.get("cabin")=="basic_economy":
                    # The policy permits a cabin-only change. Do not infer that a
                    # changed flight is lawful from the API accepting it.
                    def flights(items):return [(t.get("flight_number"),t.get("date")) for t in items if isinstance(t,dict)]
                    if flights(a.get("flights",[]))!=flights(obj.get("flights",[])):return "basic_flight"
                if n=="update_reservation_passengers" and len(a.get("passengers",[]))!=len(obj.get("passengers",[])):
                    return "passenger_count"
        if n=="book_reservation" and not 1<=len(a.get("passengers",[]))<=5:return "passenger_count"
        return None

    def commit(self):
        v=self.ready
        self.ready=None
        if not v:return None
        n,a=v.restore()
        if v.rev!=self.rev or self.validate(n,a) or Proposal.new(n,a,self.rev)!=v:
            self.notes["expired"]+=1
            return None
        self.notes["confirmed"]+=1
        return n,a,v.digest

    def intercept(self,n,a):
        if n not in WRITES[self.d]:return n,a,{}
        self.notes["proposed"]+=1
        audit=dict(proposed=n,version=self.rev)
        problem=self.validate(n,a)
        if not problem:
            tx=Proposal.new(n,a,self.rev)
            self.pending=tx
            self.notes["preview"]+=1
            return "respond",dict(content=tx.preview()),dict(audit,preview=tx.digest)
        self.notes["blocked_"+problem]+=1
        template=dict(auth="Please confirm your email or your first name, last name and zip code so I can verify your identity.",
                      user="Please provide your user ID so I can verify the details before changing anything.",
                      receipt="Please confirm the order or reservation ID so I can check the record before making any change.",
                      duplicate="That update was already submitted. Is there anything else I can help you with?",
                      basic_flight="I cannot change the flights of a basic economy reservation.",
                      identity="I cannot apply changes to a record for another user.",
                      status="The record's current status does not allow that change. What would you like to do instead?")
        return "respond",dict(content=template.get(problem,"I need to check the requested changes. Could you clarify the details?")),dict(audit,blocked=problem)

    def sent(self,n,a,obs):
        code=sha_request(canonical([n,a]))
        self.streak=self.streak+1 if self.last_hash==code else 1
        self.last_hash=code
        self.last_name=n
        self.last_failed=n!="respond" and is_error(obs)
        self.receipt(n,a,obs)

    def note(self):
        snippets=[]
        if self.current_user:
            snippets.append("Verified lookup user_id="+self.current_user+".")
        if self.receipts:
            rows=[]
            for k,v in list(self.receipts.items())[-4:]:
                if v.get("user_id")==self.current_user and self.current_user:
                    rows.append([k,v.get("status"),v.get("cabin")])
            if rows:snippets.append("Records [id,status,cabin]="+dump(rows)+".")
        if self.reject_recent:snippets.append("The proposed change was not approved. Do not assume permission.")
        if self.last_failed:snippets.append("The last lookup or action failed. Check arguments before trying again.")
        if self.streak>=2 or self.repeat_user>=2:
            snippets.append("The exchange is repeating. Use facts already supplied. Do not repeat the same question or request.")
            if self.d=="retail" and not self.auth:
                snippets.append("Authenticate by email if available, or by first name, last name and zip if available.")
            elif self.d=="airline" and not self.current_user:
                snippets.append("Use the supplied user ID to look up booking information if available.")
        if self.notes["write_ok"]:snippets.append("Successful updates: "+str(self.notes["write_ok"])+". Do not submit them again.")
        if not snippets:return ""
        return "Observed task state. "+" ".join(snippets)+" These records do not grant approval."

class AnnotatedWorker:
    """Add a transient reminder only. Do not rewrite or commit private scratch text."""
    def __init__(self,worker,evidence):
        self._w=worker
        self._state=evidence
        self._end=tuple(encode(ASSIST))
    def __getattr__(self,k):return getattr(self._w,k)
    def generate(self,key,ids,static,commit,grammar=None,limit=GEN,**kwargs):
        t=clock()
        extra=self._state.note()
        size=0
        if extra:
            if tuple(ids[-len(self._end):])!=self._end:raise ValueError("Invalid dynamic suffix")
            note=tuple(encode(msg("system",extra)))
            if len(ids)+len(note)+limit+32<=self._w.capacity:
                ids=tuple(ids[:-len(self._end)])+note+self._end
                size=len(note)
        duration=ms(t)
        text,stats=self._w.generate(key,ids,static,commit,grammar,limit,**kwargs)
        stats.update(note_tokens=size,note_ms=duration,first_ms=stats["first_ms"]+duration,
                     infer_ms=stats["infer_ms"]+duration)
        return text,stats
